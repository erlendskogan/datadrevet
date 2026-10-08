"""Fourier transform, subtasks 1-4 (Figures 1-7 and Tables 1-3 of the report).

Follows the lecture on the Fourier transform, only in 2D: scipy.fft with fftfreq
for the frequency axes, magnitude |F| and phase per frequency, the inverse DFT
returns the original, and the spectrum is shown in dB (20 log10) and clipped.

Example image: slide hm10 ("Evaluation"), participant 10 (much text and many
separate heat blobs). Participant 18 has almost no heat on the same slide and is
used as a "bare slide" reference in subtask 1. Two findings are checked on
participant 10 over all 55 slides.

All filters are real and symmetric, H(u, v) = H(-u, -v), so they change only the
magnitude and never the phase: nothing in the image moves, and the inverse DFT is
real (.real only removes round-off).

Run:  cd code && ../../../.venv/bin/python 1_fourier.py
Out:  ../figures/fourier1_spectrum.png ... fourier7_compression_curves.png
"""
import io
import lzma

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from scipy import fft, ndimage
from skimage.metrics import structural_similarity

from common import FIG_DIR, heatmap_path

SLIDES = [f"hm{i}" for i in range(1, 56)]

# Plot style shared with the other figures; series colours in a fixed order.
BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#8a4fc7"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
FIG_W = 6.0   # inches = text width of the report, so 8 pt in the figure is 8 pt on paper
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 220})


def load_gray(path):
    """Read a heatmap as greyscale in [0, 1] (PIL luma L = 0.299 R + 0.587 G + 0.114 B)."""
    return np.asarray(Image.open(path).convert("L"), dtype=float) / 255


def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


SLIDE, PARTICIPANT, CLEAN_PARTICIPANT = "hm10", 10, 18
CROP = (slice(262, 377), slice(40, 330))   # text lines + blobs, shown enlarged in Figs. 2, 4, 6
RING = 0.01                                 # ring width (cycles/pixel) for radial power
SIGMAS = [0.05, 0.1, 0.2]                   # noise levels in subtask 2
SIGMA = 0.1                                 # main example
CUTOFFS = np.round(np.arange(0.01, 0.505, 0.01), 2)
STRONG = 0.05                               # "too low" cutoff in Fig. 2 and the main HPF cutoff
DB_RANGE = (15, 65)                         # display range of the spectrum; DC (113 dB) is clipped
HP_CUTOFFS = [0.02, 0.05, 0.15]
SHARPEN_K = 1.0
PERCENTS = [0.1, 0.5, 1, 2, 5, 10, 20, 50]
SHOWN = [1, 5, 20]                          # percentages shown in Fig. 6
ERR_MAX = 0.15                              # shared colour max of the error maps in Fig. 6
JPEG_QUALITIES = [5, 10, 20, 30, 50, 70, 90, 95]
# Storage models in subtask 4. A real image has a conjugate-symmetric spectrum,
# F(-u, -v) = F(u, v)*, so only one coefficient of each pair is stored.
# (1) Float model: float32 re + float32 im + uint32 index per pair = 12 B per pair
#     = 6 B per kept coefficient. Low-frequency selection needs no indices (only the
#     radius): 4 B per coefficient. The original has 1 B per pixel.
# (2) Quantised model: per pair 8-bit log-magnitude + 8-bit phase; the positions as a
#     1-bit mask over the half plane. Both streams are compressed with LZMA, and the
#     image is reconstructed from the quantised values (so PSNR includes that error).
BYTES_TOPK, BYTES_LOWPASS = 6, 4
Q_BITS = 8

f = load_gray(heatmap_path(SLIDE, PARTICIPANT))
M, N = f.shape
MN = M * N
FY, FX = fft.fftfreq(M)[:, None], fft.fftfreq(N)[None, :]   # cycles per pixel, as fftfreq in the lecture
D = np.hypot(FX, FY)                                         # distance from DC in the frequency plane
RINGS = (D / RING).astype(int)
CENTRES = (np.arange(RINGS.max() + 1) + 0.5) * RING
dataset = {s: load_gray(heatmap_path(s, PARTICIPANT)) for s in SLIDES}   # participant 10, all slides


def apply_filter(img, H):
    """Multiply the spectrum by the filter H and transform back."""
    return fft.ifft2(fft.fft2(img) * H).real


def ideal_lp(d0):
    return (D <= d0).astype(float)


def gauss_lp(d0):
    return np.exp(-D ** 2 / (2 * d0 ** 2))


def mse(a, b):
    return np.mean((a - b) ** 2)


def mse_spectral(A, B):
    """MSE between two images computed directly from their spectra (Parseval), no inverse DFT."""
    return np.sum(np.abs(A - B) ** 2) / MN ** 2


def psnr(err):
    """PSNR in dB from an MSE. The peak value is 1 because the images are scaled to [0, 1]."""
    return 10 * np.log10(1 / err)


def ssim(img, ref):
    """Structural similarity (Wang et al. 2004) on the whole image, 7x7 window, data range 1."""
    return structural_similarity(img, ref, data_range=1.0)


def local_std(img, size=7):
    """Standard deviation in a size x size window (the SSIM window)."""
    m = ndimage.uniform_filter(img, size)
    return np.sqrt(np.maximum(ndimage.uniform_filter(img ** 2, size) - m ** 2, 0))


def ssim_split(img, ref, flat):
    """Mean SSIM over flat pixels and over structured pixels of the reference."""
    _, smap = structural_similarity(img, ref, data_range=1.0, full=True)
    return smap[flat].mean(), smap[~flat].mean()


def radial_power(F):
    """Mean power |F|^2/MN in rings of 0.01 cycles/pixel around DC.

    White noise with variance sigma^2 has expected power sigma^2 in every ring.
    """
    return np.bincount(RINGS.ravel(), (np.abs(F) ** 2).ravel() / MN) / np.bincount(RINGS.ravel())


def crossing(F, sigma):
    """Lower edge of the first ring where the image power falls below the noise power sigma^2."""
    return (int(np.argmax(radial_power(F)[1:] < sigma ** 2)) + 1) * RING


def coloured_share(slide, participant):
    """Share of clearly coloured pixels (HSV saturation > 40), a rough measure of heat coverage."""
    hsv = np.asarray(Image.open(heatmap_path(slide, participant)).convert("RGB").convert("HSV"))
    return (hsv[..., 1] > 40).mean()


def style_axes(ax, title, box=True):
    ax.set_title(title, color=INK, loc="left", pad=3)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(box)
        spine.set_color(GRID)


def show(ax, img, title, signed=False):
    """Draw a greyscale image. Signed images are scaled symmetrically around 0 (mid grey)."""
    if signed:
        v = np.percentile(np.abs(img), 99.5)
        ax.imshow(img, cmap="gray", vmin=-v, vmax=v, interpolation="nearest")
    else:
        ax.imshow(np.clip(img, 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    style_axes(ax, title)


def grid_style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def crop_aspect():
    r, c = CROP
    return (r.stop - r.start) / (c.stop - c.start)


# ============================ 1  DFT and spectrum ============================
section("1  DFT of the example image")
F = fft.fft2(f)
power = np.abs(F) ** 2
back = fft.ifft2(F)
assert np.abs(back.real - f).max() < 1e-12 and np.abs(back.imag).max() < 1e-12
assert np.isclose(np.sum(f ** 2), power.sum() / MN)   # Parseval
print(f"{SLIDE}/Heat Map ({PARTICIPANT}).png: {N}x{M} px, {MN:,} complex coefficients, "
      f"{coloured_share(SLIDE, PARTICIPANT):.1%} coloured pixels")
print(f"Inverse DFT returns the original, max deviation {np.abs(back.real - f).max():.1e}")
print(f"DC term F(0,0)/MN = {F[0, 0].real / MN:.4f} = image mean {f.mean():.4f}, "
      f"holding {power[0, 0] / power.sum():.1%} of the energy")
db = 20 * np.log10(np.abs(F) + 1e-12)
print(f"20 log10|F|: DC {db[0, 0]:.0f} dB, median {np.median(db):.0f} dB, "
      f"99.9th percentile {np.percentile(db, 99.9):.0f} dB")

ac = power.copy()
ac[0, 0] = 0
print("\nEnergy concentration (DC excluded):")
print(f"{'radius':>8} {'period (px)':>12} {'share coeff.':>13} {'share AC energy':>16}")
for r in [0.01, 0.02, 0.05, 0.1, 0.2, 0.3]:
    print(f"{r:8.2f} {1 / r:12.0f} {(D <= r).mean():13.2%} {ac[D <= r].sum() / ac.sum():16.1%}")

vert = (FX == 0) & (np.abs(FY) > 0.02)
beyond = D > 0.02
print(f"\nVertical axis (u = 0, |v| > 0.02): {power[vert].sum() / power[beyond].sum():.1%} of the power "
      f"above 0.02 in {vert.sum() / beyond.sum():.2%} of those coefficients")

# Wrap-around check: the DFT treats the image as periodic, so the top row (grey title bar)
# meets the white bottom row. A 2D Hann window removes this step.
hann = np.outer(np.hanning(M), np.hanning(N))
P_hann = np.abs(fft.fft2((f - f.mean()) * hann)) ** 2
print(f"Same share with a 2D Hann window: {P_hann[vert].sum() / P_hann[beyond].sum():.1%}; "
      f"top/bottom row means {f[0].mean():.2f}/{f[-1].mean():.2f}, left/right column means "
      f"{f[:, 0].mean():.2f}/{f[:, -1].mean():.2f}")
# Diagonal streaks: power along the 30 and 150 degree directions with and without the logo.
no_logo = f.copy()
no_logo[440:, 790:] = np.median(f)   # paint the SMI logo (bottom right) over with background
angle = np.degrees(np.arctan2(FY, FX)) % 180
diag = ((np.abs(angle - 30) < 2) | (np.abs(angle - 150) < 2)) & (D > 0.1) & (D < 0.45)
print(f"Power along the 30/150 degree streaks: {power[diag].mean() / (np.abs(fft.fft2(no_logo)) ** 2)[diag].mean():.2f} "
      f"times higher with the logo than with the logo painted over")

clean = load_gray(heatmap_path(SLIDE, CLEAN_PARTICIPANT))
rp, rp_clean = radial_power(F), radial_power(fft.fft2(clean))
band_ratio = {}
print(f"\nComparison with participant {CLEAN_PARTICIPANT} on the same slide "
      f"({coloured_share(SLIDE, CLEAN_PARTICIPANT):.1%} coloured pixels):")
for lo, hi in [(0.01, 0.10), (0.10, 0.50)]:
    band = (CENTRES > lo) & (CENTRES < hi)
    band_ratio[lo, hi] = rp[band].sum() / rp_clean[band].sum()
    print(f"  {lo:.2f}-{hi:.2f} cycles/pixel (periods {1 / hi:.0f}-{1 / lo:.0f} px): "
          f"participant {PARTICIPANT} has {band_ratio[lo, hi]:.2f} x the power")
low = (CENTRES > 0.01) & (CENTRES < 0.10)
high = CENTRES > 0.11
print(f"  per-ring ratio below 0.10: {np.round(rp[low] / rp_clean[low], 2)}; "
      f"above 0.11: {(rp[high] / rp_clean[high]).min():.2f}-{(rp[high] / rp_clean[high]).max():.2f}")
peak = CENTRES[10 + np.argmax(rp_clean[10:40])]
print(f"Peak of the bare-slide spectrum between 0.10 and 0.40: {peak:.3f} cycles/pixel "
      f"(period {1 / peak:.1f} px)")

mag_only = fft.ifft2(np.abs(F)).real
phase_only = fft.ifft2(np.exp(1j * np.angle(F))).real
print(f"Correlation with the original: magnitude only r = "
      f"{np.corrcoef(mag_only.ravel(), f.ravel())[0, 1]:.2f}, phase only r = "
      f"{np.corrcoef(phase_only.ravel(), f.ravel())[0, 1]:.2f}")

# ============================ 2  Low-pass filter =============================
section("2  Low-pass filter against high-frequency noise")
noise = np.random.default_rng(42).standard_normal(f.shape)   # same noise pattern, scaled by sigma
lowpass = {"ideal": ideal_lp, "gauss": gauss_lp}
print(f"{'sigma':>5} {'noisy':>16} {'best ideal':>26} {'best Gaussian':>26} {'Wiener (oracle)':>18} "
      f"{'P<sigma^2 from':>15}")
lp_table = []
for sigma in SIGMAS:
    g_s = f + sigma * noise
    G = fft.fft2(g_s)
    curves = {k: np.array([psnr(mse_spectral(G * H(d0), F)) for d0 in CUTOFFS]) for k, H in lowpass.items()}
    best = {k: CUTOFFS[np.argmax(c)] for k, c in curves.items()}
    ssims = {k: ssim(apply_filter(g_s, lowpass[k](best[k])), f) for k in lowpass}
    # Wiener filter H = Ps / (Ps + sigma^2) with Ps the clean image's radial power (oracle).
    wiener_H = (rp / (rp + sigma ** 2))[RINGS]
    w_img = fft.ifft2(G * wiener_H).real
    row = dict(sigma=sigma, noisy=psnr(mse(g_s, f)), noisy_ssim=ssim(g_s, f), best=best,
               psnr={k: c.max() for k, c in curves.items()}, ssim=ssims,
               wiener=psnr(mse(w_img, f)), wiener_ssim=ssim(w_img, f), cross=crossing(F, sigma))
    lp_table.append(row)
    print(f"{sigma:5.2f} {row['noisy']:6.2f} dB/{row['noisy_ssim']:.3f} "
          f"{best['ideal']:5.2f} ({row['psnr']['ideal']:5.2f} dB/{ssims['ideal']:.3f}) "
          f"{best['gauss']:5.2f} ({row['psnr']['gauss']:5.2f} dB/{ssims['gauss']:.3f}) "
          f"{row['wiener']:6.2f} dB/{row['wiener_ssim']:.3f} {row['cross']:10.2f}")
    if sigma == SIGMA:
        lp_curves, lp_best, wiener_main = curves, best, (rp / (rp + sigma ** 2))

g = f + SIGMA * noise
G = fft.fft2(g)
ssim_curves = {k: np.array([ssim(fft.ifft2(G * H(d0)).real, f) for d0 in CUTOFFS[::2]])
               for k, H in lowpass.items()}
for k, c in ssim_curves.items():
    print(f"sigma = {SIGMA}, {k:5}: SSIM-optimal cutoff {CUTOFFS[::2][np.argmax(c)]:.2f} "
          f"(SSIM {c.max():.3f}), PSNR-optimal cutoff {lp_best[k]:.2f}")
print(f"Wiener gain at the crossing ring: {wiener_main[int(round(crossing(F, SIGMA) / RING))]:.2f} "
      f"(H > 0.5 exactly where P(D) > sigma^2)")
for d0 in [STRONG, lp_best["gauss"]]:
    sx = 1 / (2 * np.pi * d0)
    diff = np.abs(apply_filter(g, gauss_lp(d0)) - ndimage.gaussian_filter(g, sx, mode="wrap")).max()
    print(f"Gaussian LPF D0 = {d0} = Gaussian blur with sigma = {sx:.2f} px in the image, "
          f"max deviation {diff:.1e} (convolution theorem)")

masks = [ideal_lp(d0) for d0 in CUTOFFS]
hits, best_cutoffs, misses = 0, [], []
for img in dataset.values():
    Fi = fft.fft2(img)
    Gi = fft.fft2(img + SIGMA * noise)
    best = CUTOFFS[np.argmin([mse_spectral(Gi * H, Fi) for H in masks])]
    best_cutoffs.append(best)
    misses.append(abs(best - crossing(Fi, SIGMA)))
    hits += misses[-1] < RING / 2
print(f"All {len(dataset)} slides (participant {PARTICIPANT}, sigma = {SIGMA}): best ideal cutoff equals the "
      f"crossing ring in {hits} of {len(dataset)} (largest miss {max(misses):.2f}); best cutoff ranges "
      f"{min(best_cutoffs):.2f}-{max(best_cutoffs):.2f}")

lp_images = {("ideal", "best"): apply_filter(g, ideal_lp(lp_best["ideal"])),
             ("gauss", "best"): apply_filter(g, gauss_lp(lp_best["gauss"])),
             ("ideal", "strong"): apply_filter(g, ideal_lp(STRONG)),
             ("gauss", "strong"): apply_filter(g, gauss_lp(STRONG))}
for (kind, which), img in lp_images.items():
    print(f"{kind:5} {which:6}: PSNR {psnr(mse(img, f)):.2f} dB, SSIM {ssim(img, f):.3f}")
clean_lp = {"best": apply_filter(f, gauss_lp(lp_best["gauss"])), "strong": apply_filter(f, gauss_lp(STRONG))}
for which, img in clean_lp.items():
    print(f"Gaussian LP of the CLEAN image ({which}): PSNR {psnr(mse(img, f)):.2f} dB, SSIM {ssim(img, f):.3f}")

FLAT = local_std(f) < 0.02   # windows with (almost) no structure in the clean image: background, blob cores
print(f"\nFlat pixels (7x7 std < 0.02): {FLAT.mean():.1%} of the image")
for name, img in [("noisy", g), (f"gauss {lp_best['gauss']}", lp_images["gauss", "best"]),
                  (f"gauss {STRONG}", lp_images["gauss", "strong"])]:
    fl, st = ssim_split(img, f, FLAT)
    print(f"SSIM {name:11}: flat {fl:.3f}, structured {st:.3f}")

# ============================ 3  High-pass filter ============================
section("3  High-pass filter for edges")
snr_before = f.var() / (SIGMA * noise).var()
print(f"No filter: image power (variance) / noise power = {10 * np.log10(snr_before):.1f} dB (sigma = {SIGMA})")
hp_filters = {f"gauss {d0}": 1 - gauss_lp(d0) for d0 in HP_CUTOFFS} | {f"ideal {STRONG}": 1 - ideal_lp(STRONG)}
for name, H in hp_filters.items():
    out = apply_filter(f, H)
    snr = out.var() / apply_filter(SIGMA * noise, H).var()
    print(f"HPF {name:10}: mean {out.mean():+.1e}, keeps {(ac * H ** 2).sum() / ac.sum():5.1%} "
          f"of the AC energy, image/noise power after the filter {10 * np.log10(snr):+.1f} dB")
sharp = apply_filter(f, 1 + SHARPEN_K * (1 - gauss_lp(STRONG)))
print(f"Sharpening f + {SHARPEN_K:g} HPF(D0 = {STRONG}): values {sharp.min():.2f} to {sharp.max():.2f} "
      f"before clipping (over- and undershoot = halos)")

# ============================ 4  Compression =================================
section("4  Compression: keep the largest Fourier coefficients")
by_magnitude = np.argsort(np.abs(F).ravel())[::-1]
by_radius = np.argsort(D.ravel(), kind="stable")
HALF = (slice(None), slice(0, N // 2 + 1))   # half plane holding one coefficient of each conjugate pair


def keep_first(order, k):
    mask = np.zeros(MN, bool)
    mask[order[:k]] = True
    return mask.reshape(M, N)


def quantised(keep):
    """Quantise the kept coefficients (8-bit log|F|, 8-bit phase), return image and LZMA bytes."""
    mag, ph = np.abs(F), np.angle(F)
    logm = np.log(mag[keep])
    lo, hi = logm.min(), logm.max()
    levels = 2 ** Q_BITS - 1
    q_mag = np.round((logm - lo) / (hi - lo) * levels)
    q_ph = np.round(ph[keep] / (2 * np.pi) * 2 ** Q_BITS) % 2 ** Q_BITS
    Fq = np.zeros_like(F)
    Fq[keep] = np.exp(lo + q_mag / levels * (hi - lo)) * np.exp(1j * q_ph * 2 * np.pi / 2 ** Q_BITS)
    Fq[0, 0] = F[0, 0]                                  # DC stored exactly (4 B, negligible)
    rec = fft.ifft2(Fq).real
    half = np.zeros_like(keep)
    half[HALF] = keep[HALF]
    stream_mask = lzma.compress(np.packbits(half[HALF]).tobytes())
    values = np.stack([q_mag, q_ph]).astype(np.uint8)[:, half[keep]]   # only the half-plane values
    stream_vals = lzma.compress(values.tobytes())
    return rec, len(stream_mask) + len(stream_vals) + 12   # + header: lo, hi, DC as float32


print(f"{'pct':>5} {'k':>8} {'PSNR':>7} {'Parseval':>9} {'SSIM':>6} {'lowfreq':>8} {'SSIM':>6} "
      f"{'nominal':>8} {'bytes':>9} {'ratio':>7} {'q bytes':>8} {'q ratio':>8} {'q PSNR':>7} {'q SSIM':>6}")
comp, reconstructions = [], {}
for p in PERCENTS:
    k = round(p / 100 * MN)
    keep = keep_first(by_magnitude, k)
    rec = fft.ifft2(F * keep).real
    rec_lp = fft.ifft2(F * keep_first(by_radius, k)).real
    rec_q, qbytes = quantised(keep)
    reconstructions[p] = rec
    row = dict(p=p, k=k, psnr=psnr(mse(rec, f)), predicted=psnr(power[~keep].sum() / MN ** 2),
               ssim=ssim(rec, f), psnr_lp=psnr(mse(rec_lp, f)), ssim_lp=ssim(rec_lp, f),
               bytes=BYTES_TOPK * k, bytes_lp=BYTES_LOWPASS * k, qbytes=qbytes,
               psnr_q=psnr(mse(rec_q, f)), ssim_q=ssim(rec_q, f))
    assert abs(row["psnr"] - row["predicted"]) < 0.05
    comp.append(row)
    print(f"{p:4g}% {k:8,} {row['psnr']:5.2f}dB {row['predicted']:7.2f}dB {row['ssim']:6.3f} "
          f"{row['psnr_lp']:6.2f}dB {row['ssim_lp']:6.3f} {MN / k:7.0f}:1 {row['bytes']:9,} "
          f"{MN / row['bytes']:6.2f}:1 {qbytes:8,} {MN / qbytes:7.1f}:1 {row['psnr_q']:5.2f}dB {row['ssim_q']:6.3f}")
gain = [r["psnr"] - r["psnr_lp"] for r in comp]
print(f"Largest |F| beats lowest frequencies by {min(gain):.1f}-{max(gain):.1f} dB PSNR; "
      f"SSIM higher at {sum(r['ssim'] > r['ssim_lp'] for r in comp)} of {len(comp)} percentages")
print(f"Bytes per kept coefficient: {BYTES_TOPK} (largest), {BYTES_LOWPASS} (low-pass); the original has 1 B/pixel")
for p in [1, 5, 20]:
    k = round(p / 100 * MN)
    for name, order in [("largest", by_magnitude), ("lowest", by_radius)]:
        fl, st = ssim_split(fft.ifft2(F * keep_first(order, k)).real, f, FLAT)
        print(f"SSIM {p:2}% {name:7}: flat {fl:.3f}, structured {st:.3f}")
CORE = FLAT & (f < 0.6)   # flat dark pixels = blob interiors
for p in SHOWN:
    e = np.abs(reconstructions[p] - f)
    print(f"mean |error| at {p}%: structured {e[~FLAT].mean():.3f}, flat {e[FLAT].mean():.3f}, "
          f"of which blob interiors {e[CORE].mean():.3f}")
    print(f"|error| at {p}%: 99th percentile {np.percentile(e, 99):.3f}, max {e.max():.3f}, "
          f"crop 99th percentile {np.percentile(e[CROP], 99):.3f}")

desc = np.sort(power.ravel())[::-1]
psnr_by_k = psnr(np.maximum(desc.sum() - np.cumsum(desc), 1e-12) / MN ** 2)   # PSNR when the k largest are kept


def k_for_psnr(target):
    return int(np.argmax(psnr_by_k >= target)) + 1


def q_bytes_for_psnr(target):
    """Interpolate the quantised-model size (log bytes against PSNR) at a target PSNR."""
    x = np.array([r["psnr_q"] for r in comp])
    y = np.log([r["qbytes"] for r in comp])
    return float(np.exp(np.interp(target, x, y))) if x.min() <= target <= x.max() else np.nan


g8 = np.round(f * 255).astype(np.uint8)


def encode(fmt, **kw):
    buf = io.BytesIO()
    Image.fromarray(g8).save(buf, fmt, **kw)
    return buf.getvalue()


png = encode("PNG", optimize=True)
assert np.array_equal(np.asarray(Image.open(io.BytesIO(png))), g8)   # lossless
k_png = len(png) // BYTES_TOPK
print(f"\nPNG (lossless): {len(png):,} B, {MN / len(png):.1f}:1, {8 * len(png) / MN:.2f} bpp. At the same size "
      f"the float model keeps {k_png / MN:.1%} of the coefficients = {psnr_by_k[k_png - 1]:.1f} dB")
print(f"{'JPEG q':>7} {'bytes':>8} {'ratio':>7} {'bpp':>6} {'PSNR':>7} {'SSIM':>6} {'float model needs':>22} "
      f"{'quantised needs':>20}")
jpeg = []
for q in JPEG_QUALITIES:
    data = encode("JPEG", quality=q)
    dec = np.asarray(Image.open(io.BytesIO(data)).convert("L"), float) / 255
    err = psnr(mse(dec, f))
    jpeg.append((q, len(data), err, ssim(dec, f)))
    need = BYTES_TOPK * k_for_psnr(err)
    need_q = q_bytes_for_psnr(err)
    def fmt(b):   # bytes the Fourier format needs for the same PSNR ("out of range" beyond the largest share tried)
        return "    out of range" if np.isnan(b) else f"{b:10,.0f} B ({b / len(data):4.1f}x)"
    print(f"{q:7} {len(data):8,} {MN / len(data):6.1f}:1 {8 * len(data) / MN:6.2f} {err:5.2f}dB "
          f"{jpeg[-1][3]:6.3f} {fmt(need)} {fmt(need_q)}")

spread = []
for img in dataset.values():
    P = np.sort((np.abs(fft.fft2(img)) ** 2).ravel())[::-1]
    discarded = P.sum() - np.cumsum(P)
    spread.append([psnr(discarded[round(p / 100 * MN) - 1] / MN ** 2) for p in PERCENTS])
spread = np.array(spread)
j5 = PERCENTS.index(5)
print(f"\nAll {len(dataset)} slides (participant {PARTICIPANT}) at 5 %: PSNR {spread[:, j5].min():.1f}-"
      f"{spread[:, j5].max():.1f} dB (median {np.median(spread[:, j5]):.1f})")
ranked = np.argsort(spread[:, j5])
print(f"Worst {', '.join(f'{SLIDES[i]} ({spread[i, j5]:.1f})' for i in ranked[:3])}, "
      f"best {', '.join(f'{SLIDES[i]} ({spread[i, j5]:.1f})' for i in ranked[::-1][:3])}")
cov = [coloured_share(s, PARTICIPANT) for s in SLIDES]
print(f"Correlation between heat coverage and PSNR at 5 %: r = {np.corrcoef(cov, spread[:, j5])[0, 1]:.2f}")


def text_share(img_path):
    """Share of dark, unsaturated pixels (slide text): luma < 0.5 and HSV saturation < 40."""
    rgb = Image.open(img_path).convert("RGB")
    sat = np.asarray(rgb.convert("HSV"))[..., 1]
    return ((sat < 40) & (np.asarray(rgb.convert("L"), float) / 255 < 0.5)).mean()


txt = [text_share(heatmap_path(s_, PARTICIPANT)) for s_ in SLIDES]
print(f"Correlation between text share and PSNR at 5 %: r = {np.corrcoef(txt, spread[:, j5])[0, 1]:.2f}")

# ================================ Figure 1 ===================================
fig = plt.figure(figsize=(FIG_W, FIG_W * M / N + 3.25))
gs = fig.add_gridspec(2, 2, height_ratios=[FIG_W * M / N, 3.0], width_ratios=[1.35, 1], hspace=0.2, wspace=0.55)
ax = fig.add_subplot(gs[0, :])
ax.imshow(f, cmap="gray", vmin=0, vmax=1)
style_axes(ax, f"(a) Greyscale image ({SLIDE}, participant {PARTICIPANT})")
r, c = CROP
ax.add_patch(Rectangle((c.start, r.start), c.stop - c.start, r.stop - r.start, fill=False,
                       edgecolor=BLUE, linewidth=1.5))

ax = fig.add_subplot(gs[1, 0])
fs_x, fs_y = fft.fftshift(fft.fftfreq(N)), fft.fftshift(fft.fftfreq(M))
im = ax.imshow(fft.fftshift(db), cmap="gray", vmin=DB_RANGE[0], vmax=DB_RANGE[1], aspect="equal",
               extent=(fs_x[0], fs_x[-1], fs_y[-1], fs_y[0]))
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("20 log$_{10}$|F| (dB)", labelpad=1)
note = dict(color="white", fontsize=7.5, ha="center", va="center",
            bbox=dict(facecolor="black", edgecolor="white", alpha=0.7, boxstyle="round,pad=0.2"))
arrow = dict(arrowstyle="-|>", color="white", linewidth=1)
ax.annotate("vertical line:\ntext lines,\nwrap-around", xy=(0.0, -0.36), xytext=(-0.3, -0.4), arrowprops=arrow, **note)
ax.annotate("diagonal streaks:\nlogo edges", xy=(0.38, 0.22), xytext=(0.22, 0.41), arrowprops=arrow, **note)
ax.annotate("", xy=(-0.38, 0.22), xytext=(0.05, 0.41), arrowprops=arrow)
ax.set_xlabel("u (cycles/pixel)")
ax.set_ylabel("v (cycles/pixel)")
ax.set_title("(b) Magnitude spectrum, centred", color=INK, loc="left", pad=3)

upto = (CENTRES <= 0.5) & (CENTRES > RING)
ax = fig.add_subplot(gs[1, 1])
ax.axvspan(0.10, 0.5, color=GRID, alpha=0.5, linewidth=0)
ax.plot(CENTRES[upto], rp[upto] / rp_clean[upto], color=PURPLE, linewidth=1.2)
ax.axhline(1, color=INK2, linewidth=0.8)
ax.axvline(0.10, color=INK2, linestyle=":", linewidth=1)
for (lo, hi), v in band_ratio.items():
    ax.plot([lo, hi], [v, v], color=INK, linestyle="--", linewidth=1.2)
    if lo < 0.1:
        ax.annotate(f"band mean {v:.2f}×\nblobs add power", (hi, v), xytext=(0.15, v + 0.45), color=INK,
                    fontsize=7.5, arrowprops=dict(arrowstyle="-", color=INK, linewidth=0.6))
    else:
        ax.text((lo + hi) / 2 + 0.03, v - 0.42, f"band mean {v:.2f}×\nheat lowers text contrast",
                ha="center", color=INK, fontsize=7.5)
ax.set_xlim(0, 0.5)
ax.set_ylim(0, 1.05 * (rp[upto] / rp_clean[upto]).max())
ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_xlabel("D (cycles/pixel)")
ax.set_ylabel(f"P$_{{{PARTICIPANT}}}$ / P$_{{{CLEAN_PARTICIPANT}}}$ (linear)")
ax.set_title(f"(c) Power ratio, heat / no heat", color=INK, loc="left", pad=3)
grid_style(ax)
fig.savefig(FIG_DIR / "fourier1_spectrum.png", bbox_inches="tight")
plt.close(fig)


def crop_grid(panels, rows, signed_flags=None):
    """Large crops in two columns (each about 0.48 text width)."""
    h = FIG_W / 2 * crop_aspect() + 0.25
    fig, axes = plt.subplots(rows, 2, figsize=(FIG_W, rows * h),
                             gridspec_kw={"hspace": 0.16, "wspace": 0.03})
    for i, (ax, (img, title)) in enumerate(zip(axes.ravel(), panels)):
        show(ax, img[CROP], title, signed=bool(signed_flags and signed_flags[i]))
    return fig


# ================================ Figure 2 ===================================
def label(img, text):
    return text if img is f else f"{text}  ({psnr(mse(img, f)):.1f} dB, SSIM {ssim(img, f):.2f})"


panels = [(f, "(a) Original"),
          (g, label(g, f"(b) Noisy, σ = {SIGMA}")),
          (lp_images["ideal", "best"], label(lp_images["ideal", "best"], f"(c) Ideal, D$_0$ = {lp_best['ideal']:.2f}")),
          (lp_images["gauss", "best"], label(lp_images["gauss", "best"], f"(d) Gaussian, D$_0$ = {lp_best['gauss']:.2f}")),
          (lp_images["ideal", "strong"], label(lp_images["ideal", "strong"], f"(e) Ideal, D$_0$ = {STRONG}")),
          (lp_images["gauss", "strong"], label(lp_images["gauss", "strong"], f"(f) Gaussian, D$_0$ = {STRONG}")),
          (clean_lp["best"], f"(g) Clean, Gaussian D$_0$ = {lp_best['gauss']:.2f}  ({psnr(mse(clean_lp['best'], f)):.1f} dB)"),
          (clean_lp["strong"], f"(h) Clean, Gaussian D$_0$ = {STRONG}  ({psnr(mse(clean_lp['strong'], f)):.1f} dB)")]
fig = crop_grid(panels, 4)
fig.savefig(FIG_DIR / "fourier2_lowpass.png", bbox_inches="tight")
plt.close(fig)

# ================================ Figure 3 ===================================
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(FIG_W, 2.3), gridspec_kw={"wspace": 0.5})
ax1.plot(CENTRES[upto], rp[upto], color=BLUE, linewidth=1.4)
for sigma in SIGMAS:
    x0 = crossing(F, sigma)
    ax1.axhline(sigma ** 2, color=INK2, linestyle="--", linewidth=0.8)
    ax1.text(0.495, sigma ** 2 * 1.3, f"σ² ({sigma})", color=INK2, fontsize=7, ha="right")
    ax1.plot(x0, sigma ** 2, "o", color=INK, markersize=4)
    ax1.annotate(f"{x0:.2f}", (x0, sigma ** 2), xytext=(-5, -4), textcoords="offset points",
                 fontsize=7, color=INK, ha="right", va="top",
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
ax1.set_yscale("log")
ax1.set_xlim(0, 0.5)
ax1.set_xlabel("D (cycles/pixel)")
ax1.set_ylabel("Mean power |F|²/MN")
ax1.set_title("(a) Image power vs. noise", color=INK, loc="left", pad=3)
grid_style(ax1)

for kind, colour, name in [("gauss", BLUE, "Gaussian"), ("ideal", ORANGE, "Ideal")]:
    y = lp_curves[kind]
    ax2.plot(CUTOFFS, y, color=colour, linewidth=1.4, label=name)
    i = int(np.argmax(y))
    ax2.plot(CUTOFFS[i], y[i], "o", color=colour, markersize=4)
    dy = 0.35 if kind == "gauss" else -0.9
    ax2.text(0.36, np.interp(0.36, CUTOFFS, y) + dy, name, color=colour, fontsize=7.5)
main = next(r for r in lp_table if r["sigma"] == SIGMA)
ax2.axhline(main["wiener"], color=AQUA, linestyle="-.", linewidth=1)
ax2.text(0.495, main["wiener"] + 0.25, "Wiener (oracle)", color=AQUA, fontsize=7, ha="right")
ax2.set_ylim(top=main["wiener"] + 1.2)
ax2.axhline(main["noisy"], color=INK2, linestyle="--", linewidth=0.8)
ax2.text(0.495, main["noisy"] + 0.3, "no filter", color=INK2, fontsize=7, ha="right")
ax2.set_xlim(0, 0.5)
ax2.set_xlabel("Cutoff D$_0$ (cycles/pixel)")
ax2.set_ylabel("PSNR (dB)")
ax2.set_title(f"(b) PSNR vs. cutoff, σ = {SIGMA}", color=INK, loc="left", pad=3)
grid_style(ax2)

d = np.linspace(0, 0.5, 501)
ax3.plot(d, (d <= lp_best["ideal"]).astype(float), color=ORANGE, linewidth=1.4, label="Ideal")
ax3.plot(d, np.exp(-d ** 2 / (2 * lp_best["gauss"] ** 2)), color=BLUE, linewidth=1.4, label="Gaussian")
ax3.plot(CENTRES[upto], wiener_main[upto], color=AQUA, linestyle="-.", linewidth=1.2, label="Wiener")
ax3.plot(d, 1 - np.exp(-d ** 2 / (2 * STRONG ** 2)), color=BLUE, linestyle="--", linewidth=1.2,
         label=f"HP, {STRONG}")
ax3.axhline(0.5, color=GRID, linewidth=0.8)
ax3.set_xlim(0, 0.5)
ax3.set_ylim(-0.03, 1.08)
ax3.set_xlabel("D (cycles/pixel)")
ax3.set_ylabel("Gain H(D)")
ax3.set_title("(c) Filter profiles", color=INK, loc="left", pad=3)
ax3.legend(frameon=False, loc="center right", bbox_to_anchor=(1.06, 0.66), fontsize=7, handlelength=1.6)
fig.savefig(FIG_DIR / "fourier3_lowpass_curves.png", bbox_inches="tight")
plt.close(fig)

# ================================ Figure 4 ===================================
hp_main = apply_filter(f, hp_filters[f"gauss {STRONG}"])
panels = [(apply_filter(f, hp_filters[f"gauss {HP_CUTOFFS[0]}"]), f"(a) Gaussian HPF, D$_0$ = {HP_CUTOFFS[0]}"),
          (hp_main, f"(b) Gaussian HPF, D$_0$ = {HP_CUTOFFS[1]}"),
          (apply_filter(f, hp_filters[f"gauss {HP_CUTOFFS[2]}"]), f"(c) Gaussian HPF, D$_0$ = {HP_CUTOFFS[2]}"),
          (sharp, f"(d) Sharpened, f + HPF (D$_0$ = {STRONG})"),
          (apply_filter(f, hp_filters[f"ideal {STRONG}"]), f"(e) Ideal HPF, D$_0$ = {STRONG}"),
          (apply_filter(g, hp_filters[f"gauss {STRONG}"]), f"(f) Gaussian HPF on noisy image, σ = {SIGMA}")]
fig = crop_grid(panels, 3, signed_flags=[True, True, True, False, True, True])
fig.savefig(FIG_DIR / "fourier4_highpass.png", bbox_inches="tight")
plt.close(fig)

# ================================ Figure 5 ===================================
def split_view(ax, left, right, title, left_label, right_label):
    """One full-width panel: left half from one image, right half from another."""
    comp_img = np.concatenate([left[:, :N // 2], right[:, N // 2:]], axis=1)
    ax.imshow(np.clip(comp_img, 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
    ax.axvline(N / 2 - 0.5, color=BLUE, linewidth=1.5)
    box = dict(facecolor="white", edgecolor=BLUE, boxstyle="round,pad=0.25")
    ax.text(N / 2 - 12, M - 14, left_label, ha="right", va="bottom", fontsize=8, color=INK, bbox=box)
    ax.text(N / 2 + 12, M - 14, right_label, ha="left", va="bottom", fontsize=8, color=INK, bbox=box)
    style_axes(ax, title)


v_hp = np.percentile(np.abs(hp_main), 99)
hp_display = 0.5 + hp_main / (2 * v_hp)   # 0 -> mid grey, contrast stretched to the 99th percentile
for name, left, right, title, ll, rl in [
        ("fourier5_full_lowpass", g, lp_images["gauss", "best"], "Noisy image (left half) and low-pass filtered (right half)",
         f"noisy, σ = {SIGMA}", f"Gaussian LP, D$_0$ = {lp_best['gauss']:.2f}"),
        ("fourier5_full_highpass", f, hp_display, "Original (left half) and high-pass filtered (right half)",
         "original", f"Gaussian HP, D$_0$ = {STRONG}")]:
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_W * M / N + 0.25))
    split_view(ax, left, right, title, ll, rl)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)

# ================================ Figure 6 ===================================
h = FIG_W / 2 * crop_aspect() + 0.25
fig, axes = plt.subplots(3, 2, figsize=(FIG_W, 3 * h), gridspec_kw={"hspace": 0.16, "wspace": 0.03})
for j, p in enumerate(SHOWN):
    rec = reconstructions[p]
    row = next(r for r in comp if r["p"] == p)
    show(axes[j, 0], rec[CROP], f"({'ace'[j]}) {p} % kept  ({row['psnr']:.1f} dB, SSIM {row['ssim']:.2f})")
    im = axes[j, 1].imshow(np.abs(rec - f)[CROP], cmap="Blues", vmin=0, vmax=ERR_MAX, interpolation="nearest")
    style_axes(axes[j, 1], f"({'bdf'[j]}) |error|, {p} % kept")
pos = axes[2, 1].get_position()
top = axes[0, 1].get_position()
cax = fig.add_axes([pos.x1 + 0.015, pos.y0, 0.015, top.y1 - pos.y0])
cb = fig.colorbar(im, cax=cax, extend="max")
cb.set_label(f"|error| (shared scale, clipped at {ERR_MAX})")
fig.savefig(FIG_DIR / "fourier6_compression.png", bbox_inches="tight")
plt.close(fig)

# Full image in three vertical strips: 1 %, 5 % and 20 % kept
third = N // 3
strips = np.concatenate([reconstructions[1][:, :third], reconstructions[5][:, third:2 * third],
                         reconstructions[20][:, 2 * third:]], axis=1)
fig, ax = plt.subplots(figsize=(FIG_W, FIG_W * M / N + 0.25))
ax.imshow(np.clip(strips, 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
box = dict(facecolor="white", edgecolor=BLUE, boxstyle="round,pad=0.25")
for k, p in enumerate(SHOWN):
    if k:
        ax.axvline(k * third - 0.5, color=BLUE, linewidth=1.5)
    ax.text(k * third + third / 2, M - 14, f"{p} % kept", ha="center", va="bottom", fontsize=8, color=INK, bbox=box)
style_axes(ax, "Full image in three strips: 1 %, 5 % and 20 % of the coefficients kept")
fig.savefig(FIG_DIR / "fourier6_compression_full.png", bbox_inches="tight")
plt.close(fig)

# ================================ Figure 7 ===================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 3.0), gridspec_kw={"wspace": 0.3})
ax1.fill_between(PERCENTS, spread.min(axis=0), spread.max(axis=0), color=BLUE, alpha=0.15, linewidth=0,
                 label=f"Largest |F|, range over {len(dataset)} slides")
ax1.plot(PERCENTS, [r["psnr"] for r in comp], color=BLUE, linewidth=1.4, marker="o", markersize=3.5,
         label=f"Largest |F|, {SLIDE}")
ax1.plot(PERCENTS, [r["psnr_lp"] for r in comp], color=ORANGE, linewidth=1.4, marker="o", markersize=3.5,
         label=f"Lowest frequencies, {SLIDE}")
ax1.set_xscale("log")
ax1.set_xticks(PERCENTS, [f"{p:g}" for p in PERCENTS])
ax1.set_xticks([], minor=True)
ax1.set_xlabel("Coefficients kept (%)")
ax1.set_ylabel("PSNR (dB)")
ax1.set_title("(a) Quality vs. share of coefficients", color=INK, loc="left", pad=3)
ax1.legend(frameon=False, loc="upper left", fontsize=7)
grid_style(ax1)

bpp = lambda b: MN / np.asarray(b, float)   # compression ratio against 1 byte per pixel
ax2.plot(bpp([r["bytes"] for r in comp]), [r["psnr"] for r in comp], color=BLUE, linewidth=1.4,
         marker="o", markersize=3.5, label="Fourier, largest |F|, float")
ax2.plot(bpp([r["qbytes"] for r in comp]), [r["psnr_q"] for r in comp], color=PURPLE, linewidth=1.4,
         marker="s", markersize=3.5, label="Fourier, largest |F|, 8-bit + LZMA")
ax2.plot(bpp([r["bytes_lp"] for r in comp]), [r["psnr_lp"] for r in comp], color=ORANGE, linewidth=1.4,
         marker="o", markersize=3.5, label="Fourier, lowest freq., float")
ax2.plot(bpp([b for _, b, _, _ in jpeg]), [e for _, _, e, _ in jpeg], color=AQUA, linewidth=1.4, marker="o",
         markersize=3.5, label="JPEG, q = 5 ... 95")
ax2.axvspan(0.2, 1, color=GRID, alpha=0.7, linewidth=0)
ax2.text(0.55, 21, "file larger\nthan original", color=INK2, fontsize=6.8, ha="center", va="bottom")
q5 = next(r for r in comp if r["p"] == 5)
ax2.annotate("", xy=(MN / jpeg[0][1], jpeg[0][2]), xytext=(MN / q5["qbytes"], q5["psnr_q"]),
             arrowprops=dict(arrowstyle="<->", color=INK, linewidth=0.9))
ax2.text(260, q5["psnr_q"] + 5.5,
         f"5 % kept needs\n{q5['qbytes'] / jpeg[0][1]:.1f}× the bytes\nof JPEG q = 5", ha="center", va="top",
         fontsize=6.8, color=INK)
for x, text, ls in [(1, "8-bit original (1:1)", ":"), (bpp(len(png)), f"PNG, lossless ({bpp(len(png)):.1f}:1)", "--")]:
    ax2.axvline(x, color=INK2, linestyle=ls, linewidth=0.9, label=text)
ax2.set_xscale("log")
ax2.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100, 500], ["0.5", "1", "2", "5", "10", "20", "50", "100", "500"])
ax2.set_xticks([], minor=True)
ax2.set_xlim(0.2, 900)
ax2.set_ylim(18, 80)
ax2.set_yticks(range(20, 61, 10))
ax2.set_xlabel("Compression ratio N:1 (log scale)")
ax2.set_ylabel("PSNR (dB)")
ax2.set_title("(b) Quality vs. compression ratio", color=INK, loc="left", pad=3)
ax2.legend(loc="upper right", fontsize=6.6, handlelength=1.8, labelspacing=0.25, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
grid_style(ax2)
fig.savefig(FIG_DIR / "fourier7_compression_curves.png", bbox_inches="tight")
plt.close(fig)

section("Figures")
print(f"Fourier 5 % (8-bit + LZMA) vs JPEG q=5: {q5['qbytes']:,} vs {jpeg[0][1]:,} B at "
      f"{q5['psnr_q']:.1f} vs {jpeg[0][2]:.1f} dB")
for name in ["fourier1_spectrum", "fourier2_lowpass", "fourier3_lowpass_curves", "fourier4_highpass",
             "fourier5_full_lowpass", "fourier5_full_highpass", "fourier6_compression", "fourier6_compression_full",
             "fourier7_compression_curves"]:
    print(FIG_DIR / f"{name}.png")
