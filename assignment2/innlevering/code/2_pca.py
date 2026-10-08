"""Task 2 - PCA on grayscale heatmaps ("eigen-heatmaps").

Follows the six steps of the assignment, implemented from scratch with NumPy/SciPy:
1. images -> matrix X (one row per image, one column per pixel)
2. covariance matrix  3. eigenvalues/eigenvectors  4. sort in descending order
5. select the top k eigenvectors  6. project onto the subspace
Then reconstruction, explained variance, reconstructions for several k, MSE, the
choice of k (held-out error, one-standard-error rule) and the compression/quality
trade-off (stored values and bytes).

One resolution and one PCA are used for every number and figure: 160x90 pixels
(d = 14,400), the largest size where the d x d covariance matrix (1.7 GB) and its
eigen-decomposition fit in memory here. Checks: sklearn.decomposition.PCA, the
equivalent n x n Gram-matrix route (used for the 50 cross-validation fits), and
three robustness checks (heat channel, 480x270, 38 face images).

Data: the participants on slide hm20. The two images without any heat (missing
eye-tracking data, identical copies of the bare slide) are removed.

In:  data/heatmap-performance/hm20/Heat Map (0..39).png
Out: figures/pca_*.png
Run: cd code && ../../../.venv/bin/python 2_pca.py   (about 10 minutes, 3.5 GB RAM)
"""
import os
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg
from matplotlib.patches import Circle
from PIL import Image
from skimage.data import lfw_subset

from common import FIG_DIR, heatmap_path

SLIDE = "hm20"
N_PART = 40
SIZE = (160, 90)                   # (width, height): d = 14,400
SIZE_CHECK = (480, 270)            # resolution check (Gram route)
THRESHOLD = 0.90                   # variance rule used as a reference
SHOW = [7, 10]                     # participants in the reconstruction figure
DIFF = 7                           # participant with marked fixations
K_GRID = [2, 5, 10, None, 30]     # k in the reconstruction figure (None = the chosen k)
# isolated fixations of participant 7 discussed in the text, (x, y) in 960x540 pixels
SPOTS = {"A": (432, 117), "B": (474, 470), "C": (176, 514)}
TEXTWIDTH = 5.9                    # inches; figures are included at \textwidth
K_MAX_CV = 29                      # smallest training fold has 30 images -> rank 29
VMIN = 0.3                         # grey scale [0.3, 1] for display: darkest heat is ~0.3
INTERP = os.environ.get("PCA_INTERP", "lanczos")   # display upsampling of the 160x90 images

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200, "savefig.dpi": 300})


def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# ------------------------------- data loading --------------------------------
def load_rgb(participant):
    return np.asarray(Image.open(heatmap_path(SLIDE, participant)).convert("RGB"))


def to_luma(rgb, size):
    """PIL luma L = 0.299 R + 0.587 G + 0.114 B, Lanczos downscaling, scaled to [0, 1]."""
    return np.asarray(Image.fromarray(rgb).convert("L").resize(size, Image.LANCZOS), dtype=np.float64) / 255


def to_heat(rgb, size):
    """Heat channel as in the blob section: clip((120 - hue) / 120, 0, 1) * saturation."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float64)
    hue, sat = hsv[..., 0], hsv[..., 1] / 255
    hue = np.where(hue > 150, 0, hue)                 # red wraps around the hue circle
    heat = (np.clip((120 - hue) / 120, 0, 1) * sat).astype(np.float32)
    return np.clip(np.asarray(Image.fromarray(heat).resize(size, Image.LANCZOS), dtype=np.float64), 0, 1)


# ------------------------------ PCA from scratch ------------------------------
def pca_fit(X):
    """Steps 2-4: covariance matrix, eigen-decomposition, sorting.
    Centred data from n images have rank <= n-1, so all other eigenvalues are zero and
    only the n largest eigenpairs are computed (scipy.linalg.eigh with subset_by_index);
    a full np.linalg.eigh would need more memory than this machine has at d = 14,400.
    Returns the mean image, the eigenvalues (descending), the eigenvectors (columns) and
    the total variance trace(C) = sum of all d eigenvalues."""
    n, d = X.shape
    mean = X.mean(axis=0)
    Xc = X - mean                                     # centring
    cov = Xc.T @ Xc / (n - 1)                         # step 2: d x d covariance matrix
    total = np.trace(cov)
    eigvals, eigvecs = scipy.linalg.eigh(cov, subset_by_index=[d - n, d - 1], driver="evr",
                                         overwrite_a=True, check_finite=False)   # step 3
    order = np.argsort(eigvals)[::-1]                 # step 4: sort in descending order
    return mean, np.clip(eigvals[order], 0, None), eigvecs[:, order], total


def select_components(eigvecs, k):
    """Step 5: the top k eigenvectors form V_k (d x k)."""
    return eigvecs[:, :k]


def pca_project(X, mean, Vk):
    """Step 6: project onto the k-dimensional subspace, (n x d) -> (n x k)."""
    return (X - mean) @ Vk


def pca_reconstruct(Z, mean, Vk):
    """Back to pixel space: x_hat = mean + V_k z, (n x k) -> (n x d)."""
    return Z @ Vk.T + mean


def pca_fit_gram(X):
    """The same PCA from the n x n Gram matrix: if G u = w u with G = Xc Xc^T / (n-1),
    then v = Xc^T u / sqrt((n-1) w) is a unit eigenvector of the covariance matrix with
    the same eigenvalue w. Used for the 50 cross-validation fits and the checks."""
    mean = X.mean(axis=0)
    Xc = X - mean
    G = Xc @ Xc.T / (X.shape[0] - 1)
    w, U = np.linalg.eigh(G)
    order = np.argsort(w)[::-1]
    w, U = np.clip(w[order], 0, None), U[:, order]
    keep = w > 1e-12 * w[0]
    V = Xc.T @ U[:, keep] / np.sqrt(w[keep] * (X.shape[0] - 1))
    return mean, w, V


def k_for(cum, t):
    return int(np.argmax(cum >= t - 1e-12)) + 1


def psnr(mse):
    return 10 * np.log10(1 / mse)


def knee(x, y):
    """Knee of a decreasing curve: scale x and y to [0, 1] and return the index farthest
    below the straight line between the end points."""
    xs = (x - x[0]) / (x[-1] - x[0])
    ys = (y - y[-1]) / (y[0] - y[-1])
    return int(np.argmax((1 - xs) - ys))


def cv_curve(data, k_max=K_MAX_CV, reps=10, folds=5):
    """Held-out MSE for k = 0..k_max, 10 x 5-fold CV. Returns (folds x k) errors."""
    m = len(data)
    out = []
    for rep in range(reps):
        idx = np.random.default_rng(rep).permutation(m)
        for f in range(folds):
            te = idx[f * m // folds:(f + 1) * m // folds]
            tr = np.setdiff1d(idx, te)
            m_tr, _, V_tr = pca_fit_gram(data[tr])
            out.append([np.mean((data[te] - pca_reconstruct(pca_project(data[te], m_tr, V_tr[:, :k]),
                                                             m_tr, V_tr[:, :k])) ** 2)
                        for k in range(k_max + 1)])
    return np.array(out)


# ============================ Step 1: data matrix =============================
section("Step 1  Images -> matrix")
rgbs_all = [load_rgb(p) for p in range(N_PART)]
# share of saturated (coloured) pixels; the bare slide has 0.5 % (red title, logo)
coloured = np.array([(cv2.cvtColor(im, cv2.COLOR_RGB2HSV)[..., 1] > 100).mean() for im in rgbs_all])
empty = [p for p in range(N_PART) if coloured[p] < 0.01]
print(f"Images without heat (< 1 % coloured pixels): {empty}, "
      f"others have {np.delete(coloured, empty).min():.1%}-{coloured.max():.1%} coloured pixels")
keep = [p for p in range(N_PART) if p not in empty]
row = {p: i for i, p in enumerate(keep)}               # participant number -> row in X
rgbs = [rgbs_all[p] for p in keep]
images = np.stack([to_luma(im, SIZE) for im in rgbs])
n, h, w = images.shape
d = h * w
X = images.reshape(n, d)
print(f"{n} images from {SLIDE}, {w}x{h} px -> X has shape {X.shape}")
X_all = np.stack([to_luma(im, SIZE) for im in rgbs_all]).reshape(N_PART, -1)
_, ev40, _ = pca_fit_gram(X_all)
print(f"Check with all 40 images: PC1 {ev40[0] / ev40.sum():.1%}, "
      f"k for 90 % = {k_for((ev40 / ev40.sum()).cumsum(), .9)}")

# ===================== Steps 2-4: covariance and eigenpairs ===================
section("Steps 2-4  Covariance matrix, eigenvalues and sorting")
t0 = time.time()
# Optional cache of the eigen-decomposition (it takes several minutes): set the
# environment variable PCA_CACHE to a .npz path to reuse it when only re-plotting.
cache = os.environ.get("PCA_CACHE")
if cache and os.path.exists(cache):
    with np.load(cache) as f:
        mean, eigvals, eigvecs, total = f["mean"], f["eigvals"], f["eigvecs"], float(f["total"])
    print(f"Loaded the eigen-decomposition from {cache}")
else:
    mean, eigvals, eigvecs, total = pca_fit(X)
    if cache:
        np.savez(cache, mean=mean, eigvals=eigvals, eigvecs=eigvecs, total=total)
print(f"Covariance matrix {d} x {d} ({d * d * 8 / 1e9:.1f} GB), eigen-decomposition {time.time() - t0:.0f} s")
ratio = eigvals / total
cum = ratio.cumsum()
rank = int((eigvals > 1e-10 * eigvals[0]).sum())
print(f"Non-zero eigenvalues: {rank} (n-1 = {n - 1}); sum of the computed eigenvalues / trace = {eigvals.sum() / total:.6f}")
for i in range(5):
    print(f"  PC{i + 1}: {ratio[i]:.1%} (cumulative {cum[i]:.1%})")
k90 = k_for(cum, THRESHOLD)
for t in (0.5, 0.8, 0.9, 0.99):
    print(f"  >= {t:.0%} explained variance: k = {k_for(cum, t)} ({cum[k_for(cum, t) - 1]:.1%})")

# ===================== Steps 5-6 + reconstruction, all k ======================
section(f"Steps 5-6  Projection, reconstruction and MSE (all {n} images)")
mse_train = [np.mean((X - mean) ** 2)]          # k = 0: the mean image
for k in range(1, rank + 1):
    Vk = select_components(eigvecs, k)
    mse_train.append(np.mean((X - pca_reconstruct(pca_project(X, mean, Vk), mean, Vk)) ** 2))
mse_train = np.array(mse_train)
stored = lambda k: n * k + k * d + d            # coefficients + eigenvectors + mean image (values)
print(f"MSE at k = {rank}: {mse_train[rank]:.1e} (exact reconstruction)")
print(f"Check k={k90}: MSE {mse_train[k90]:.6f} = (n-1)/(n d) * sum of discarded eigenvalues "
      f"= {eigvals[k90:].sum() * (n - 1) / (n * d):.6f}")
print(f"Break-even k (stored values = n d): {(n - 1) * d / (n + d):.1f}")

section("Checks: sklearn and the Gram-matrix route")
from sklearn.decomposition import PCA
sk = PCA(n_components=rank).fit(X)
print(f"Max difference in explained variance ratio: {np.abs(sk.explained_variance_ratio_ - ratio[:rank]).max():.1e}")
dots = np.abs(np.sum(sk.components_[:10] * eigvecs[:, :10].T, axis=1))
print(f"|cos| between the first 10 eigenvectors: min {dots.min():.6f}")
m_g, _, V_g = pca_fit_gram(X)
Vk = select_components(eigvecs, 10)
print(f"Gram vs covariance, k=10 reconstruction max diff: "
      f"{np.abs(pca_reconstruct(pca_project(X, m_g, V_g[:, :10]), m_g, V_g[:, :10]) - pca_reconstruct(pca_project(X, mean, Vk), mean, Vk)).max():.1e}")

# ======================= Held-out error: repeated 5-fold CV ===================
section("Held-out reconstruction error, 10 x 5-fold CV (fit on 30-31, reconstruct 7-8)")
cv_mse = cv_curve(X)
cv_mean = cv_mse.mean(axis=0)
se5 = cv_mse.std(axis=0, ddof=1) / np.sqrt(5)            # SE of one 5-fold estimate
se50 = cv_mse.std(axis=0, ddof=1) / np.sqrt(len(cv_mse))
for k in [0, 5, 10, 11, 15, 20, 24, K_MAX_CV]:
    print(f"  k={k:>2}: held-out MSE {cv_mean[k]:.5f} (SE {se5[k]:.5f}), PSNR {psnr(cv_mean[k]):.1f} dB, "
          f"{cv_mean[k] / cv_mean[0]:.0%} of k=0")

# ================================ Choosing k ==================================
section("Choosing k")
# one-standard-error rule: the smallest k whose held-out MSE is not more than one
# standard error above the best held-out MSE
k_best = int(cv_mean.argmin())
thr = cv_mean[k_best] + se5[k_best]
k_opt = int(np.argmax(cv_mean <= thr))
k_1se50 = int(np.argmax(cv_mean <= cv_mean[k_best] + se50[k_best]))
print(f"Best held-out MSE at k = {k_best}: {cv_mean[k_best]:.5f}; threshold best + 1 SE = {thr:.5f}")
print(f"One-SE rule: k = {k_opt} (held-out {cv_mean[k_opt]:.5f}, margin {thr - cv_mean[k_opt]:.5f}; "
      f"k-1 = {k_opt - 1}: {cv_mean[k_opt - 1]:.5f}); with SE over all 50 folds: k = {k_1se50}")
diff = cv_mse[:, :-1] - cv_mse[:, 1:]
z = diff.mean(axis=0) / (diff.std(axis=0, ddof=1) / np.sqrt(len(diff)))
print(f"Paired gain of each extra component, in standard errors: min {z.min():.1f}")
ks = np.arange(0, rank + 1)
s = np.array([stored(k) for k in ks], dtype=float)
k_knee = knee(s, mse_train)
print(f"Storage-aware knee (fitted MSE vs stored values, both scaled to [0, 1]): k = {k_knee}")
print(f"90 % variance rule: k = {k90}; explained at k={k_opt}: {cum[k_opt - 1]:.1%}")
print(f"Held-out MSE at k={k_knee} is {cv_mean[k_knee] / cv_mean[k_opt] - 1:.0%} higher than at k={k_opt}")

# ============================ Storage in bytes ================================
section("Storage: values and bytes")
# originals: 8-bit pixels, n*d bytes. float32: 4 bytes per stored value.
# 8-bit basis: mean image and eigenvectors quantised to 8 bits (plus a float32 offset
# and scale per vector), coefficients kept as float32.
bytes_f32 = lambda k: 4 * stored(k)
bytes_q8 = lambda k: (k + 1) * d + (k + 1) * 8 + 4 * n * k


def quantise(v):
    lo, hi = v.min(), v.max()
    return np.round((v - lo) / (hi - lo) * 255) / 255 * (hi - lo) + lo


def mse_q8(k):
    Vq = np.stack([quantise(eigvecs[:, i]) for i in range(k)], axis=1) if k else eigvecs[:, :0]
    Z = pca_project(X, mean, eigvecs[:, :k])           # coefficients from the exact basis
    return np.mean((X - pca_reconstruct(Z, quantise(mean), Vq)) ** 2)


table_k = sorted(set([0, 2, 5, k_knee, k_opt, k90, K_MAX_CV, rank]))
q8_dmse = max(abs(mse_q8(k) - mse_train[k]) for k in table_k)
print(f"{'k':>3} {'expl %':>7} {'MSE':>9} {'PSNR':>6} {'test MSE':>9} {'tPSNR':>6} {'values':>7} {'f32':>6} {'8bit':>6}")
for k in table_k:
    tm = f"{cv_mean[k]:>9.5f} {psnr(cv_mean[k]):>6.1f}" if k <= K_MAX_CV else f"{'-':>9} {'-':>6}"
    tp = f"{psnr(mse_train[k]):>6.1f}" if mse_train[k] > 1e-20 else f"{'inf':>6}"
    print(f"{k:>3} {(cum[k - 1] if k else 0) * 100:>7.1f} {mse_train[k]:>9.5f} {tp} {tm} "
          f"{n * d / stored(k):>6.2f}x {n * d / bytes_f32(k):>5.2f}x {n * d / bytes_q8(k):>5.2f}x")
print(f"(original: {n * d:,} 8-bit pixels = bytes); largest MSE change from the 8-bit basis: {q8_dmse:.1e}")
print(f"Per new image with a shared basis: {d} bytes -> {k_opt} float32 coefficients = {4 * k_opt} bytes, "
      f"{d / (4 * k_opt):.0f}x")

# ============================ Robustness checks ===============================
section("Robustness checks")
H = np.stack([to_heat(im, SIZE) for im in rgbs]).reshape(n, d)
_, ev_heat, _ = pca_fit_gram(H)
cum_heat = (ev_heat / ev_heat.sum()).cumsum()
print(f"Heat channel: PC1 {ev_heat[0] / ev_heat.sum():.1%}; k for 90 %: {k_for(cum_heat, .9)}")
rgb7 = rgbs[row[DIFF]]
lum_full = np.asarray(Image.fromarray(rgb7).convert("L"), dtype=float) / 255
hsv7 = cv2.cvtColor(rgb7, cv2.COLOR_RGB2HSV).astype(int)
hue7, sat7 = hsv7[..., 0], hsv7[..., 1]
print(f"Participant {DIFF}, full resolution, median luma per colour of the colour map:")
for lab, sel in [("green", (sat7 >= 100) & (hue7 >= 40) & (hue7 <= 75)),
                 ("yellow", (sat7 >= 100) & (hue7 >= 20) & (hue7 <= 35)),
                 ("red core", (sat7 >= 150) & ((hue7 <= 5) | (hue7 >= 175)))]:
    print(f"  {lab:>10}: luma {np.median(lum_full[sel]):.2f}")
X_hi = np.stack([to_luma(im, SIZE_CHECK) for im in rgbs]).reshape(n, -1)
_, ev_hi, _ = pca_fit_gram(X_hi)
cum_hi = (ev_hi / ev_hi.sum()).cumsum()
print(f"{SIZE_CHECK[0]}x{SIZE_CHECK[1]} (Gram): PC1 {ev_hi[0] / ev_hi.sum():.1%}; k for 90 %: {k_for(cum_hi, .9)}; "
      f"max |difference| to {w}x{h}: {np.abs(cum_hi[:rank] - cum[:rank]).max():.1%}")
F = lfw_subset()[:n].reshape(n, -1)
_, ev_f, _ = pca_fit_gram(F)
cum_f = (ev_f / ev_f.sum()).cumsum()
cv_f = cv_curve(F).mean(axis=0)
print(f"{n} faces (LFW, 25x25): PC1 {ev_f[0] / ev_f.sum():.1%}; k for 50/90 %: {k_for(cum_f, .5)}/{k_for(cum_f, .9)}; "
      f"held-out at k={k_opt}: faces {cv_f[k_opt] / cv_f[0]:.0%} of the k=0 error, heatmaps {cv_mean[k_opt] / cv_mean[0]:.0%}")

# ============================ Reconstructions =================================
section("Reconstructions of single participants")
err0 = {p: np.mean((X[row[p]] - mean) ** 2) for p in keep}
p_typ, p_out = min(err0, key=err0.get), max(err0, key=err0.get)
print(f"k = 0 error: closest to the mean {p_typ} ({err0[p_typ]:.4f}), farthest {p_out} ({err0[p_out]:.4f})")
K_GRID = [k_opt if k is None else k for k in K_GRID]
K_ALL = sorted(set([0] + K_GRID + [k_opt, k90, rank]))
recon = {}
for p in sorted(set(SHOW + [p_typ, 23, p_out])):
    for k in K_ALL:
        Vk = select_components(eigvecs, k)
        recon[p, k] = pca_reconstruct(pca_project(X[row[p]:row[p] + 1], mean, Vk), mean, Vk).reshape(h, w)
    e = {k: np.mean((images[row[p]] - recon[p, k]) ** 2) for k in K_ALL}
    print(f"  participant {p}: MSE " + ", ".join(f"k={k}: {e[k]:.4f}" for k in (0, 5, 10, k_opt, 30))
          + f"; k={k_opt} keeps {e[k_opt] / e[0]:.0%} of the k=0 error")
orig7 = images[row[DIFF]]
err7 = {k: np.abs(orig7 - recon[DIFF, k]) for k in K_ALL}
bare = to_luma(rgbs_all[empty[0]], SIZE)
own = np.abs(orig7 - bare) > 0.1
for k in (0, 10, k_opt):
    e2 = err7[k] ** 2
    print(f"  participant {DIFF}, k={k}: {e2[own].sum() / e2.sum():.0%} of the squared error in own heat "
          f"({own.mean():.0%} of the pixels), max |x - x_hat| {err7[k].max():.2f}")
sv = w / 960
yy, xx = np.mgrid[0:h, 0:w] / sv
K_SPOT = [0, 5, 10, k_opt, 30, rank]
print("  mean luma inside the circles: " + ", ".join(f"k={k}" for k in K_SPOT))
for lab, (x, y) in SPOTS.items():
    m = (xx - x) ** 2 + (yy - y) ** 2 < 30 ** 2
    print(f"  spot {lab}: original {orig7[m].mean():.2f}; " + ", ".join(f"{recon[DIFF, k][m].mean():.2f}" for k in K_SPOT))
    # contributions of the first 10 components to the spot (negative = darker)
    z7 = pca_project(X[row[DIFF]:row[DIFF] + 1], mean, eigvecs[:, :10])[0]
    contrib = [(z7[i] * eigvecs[:, i].reshape(h, w)[m].mean()) for i in range(10)]
    print(f"      change of spot luma by PC1-10: " + " ".join(f"{c:+.2f}" for c in contrib))

# ================================== Figures ===================================
# crop to the region that holds 98 % of the pixel standard deviation (the title bar and
# the right part of the slide are the same in all images)
sd = images.std(axis=0)
c1 = int(np.argmax(np.cumsum(sd.sum(axis=0)) / sd.sum() > 0.98)) + 1
r0 = int(np.argmax(np.cumsum(sd.sum(axis=1)) / sd.sum() > 0.02))
print(f"\nCrop for the figures: x 0-{c1 / sv:.0f}, y {r0 / sv:.0f}-540 of 960x540 ({c1 / w:.0%} of the width)")
crop = lambda im: im[r0:, :c1]
extent = (0, c1 / sv, 540, r0 / sv)                 # crops drawn in 960x540 coordinates
bare_full = np.asarray(Image.open(heatmap_path(SLIDE, empty[0])).convert("L"), dtype=float)[
    int(r0 / sv):, :int(c1 / sv)] / 255


def clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def mark_spots(ax, color=AQUA):
    for lab, (x, y) in SPOTS.items():
        ax.add_patch(Circle((x, y), 38, fill=False, edgecolor=color, linewidth=1.3, linestyle="--"))
        ax.text(x + 34, y - 30, lab, color=color, fontsize=8, fontweight="bold")


def show(ax, img, **kw):
    """Grey image upsampled smoothly for display (bilinear), cropped."""
    ax.imshow(crop(np.clip(img, 0, 1)), cmap="gray", vmin=VMIN, vmax=1, extent=extent,
              interpolation=INTERP, **kw)


# 1) explained variance: (a) spectrum, (b) robustness checks
fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.5), gridspec_kw={"wspace": 0.3})
x = np.arange(1, rank + 1)
a1.bar(x, ratio[:rank] * 100, color=BLUE, width=0.7, label="Per component")
a1.plot(x, cum[:rank] * 100, color=INK, marker="o", markersize=2, linewidth=1, label="Cumulative")
a1.axhline(90, color=INK2, linestyle="--", linewidth=0.7)
a1.axvline(k90, color=INK2, linestyle=":", linewidth=0.8)
a1.axvline(k_opt, color=ORANGE, linestyle=":", linewidth=0.9)
a1.plot(k_opt, cum[k_opt - 1] * 100, "o", color=ORANGE, markersize=4)
a1.text(k_opt - 0.6, 6, f"chosen\nk = {k_opt}\n({cum[k_opt - 1]:.0%})", color=ORANGE, fontsize=7, ha="right")
a1.text(k90 + 0.6, 6, f"90 %:\nk = {k90}", color=INK2, fontsize=7)
a1.set_xlabel("Number of components k")
a1.set_ylabel("Explained variance (%)")
a1.set_ylim(0, 103)
a1.set_title(f"(a) Heatmaps, luma, {w}×{h}", fontsize=8)
a1.legend(frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1, 0.3))
for c, lab, col, ls in [(cum, f"Luma {w}×{h}", BLUE, "-"), (cum_hi, f"Luma {SIZE_CHECK[0]}×{SIZE_CHECK[1]}", INK, "--"),
                        (cum_heat, f"Heat channel {w}×{h}", ORANGE, "-"), (cum_f, f"{n} faces (LFW)", AQUA, "-")]:
    a2.plot(np.arange(0, rank + 1), np.r_[0, c[:rank]] * 100, color=col, linestyle=ls, linewidth=1.3, label=lab)
a2.axhline(90, color=INK2, linestyle="--", linewidth=0.7)
a2.set_xlabel("Number of components k")
a2.set_ylabel("Cumulative explained (%)")
a2.set_ylim(0, 103)
a2.set_title("(b) Robustness checks", fontsize=8)
a2.legend(frameon=False, fontsize=7, loc="lower right")
for a in (a1, a2):
    a.grid(axis="y", color=GRID, linewidth=0.7)
    a.set_axisbelow(True)
fig.savefig(FIG_DIR / "pca_explained_variance.png", bbox_inches="tight")
plt.close(fig)

# 2) the bare slide at full resolution with the code lines named in the text, the mean
#    image and PC1-PC4 over a faint copy of the slide, shared symmetric colour bar
LINE_BANDS = [("top lines", 118, 268, BLUE), ("middle band", 292, 446, ORANGE),
              ("bottom lines", 468, 538, AQUA)]     # y ranges in 960x540 pixels
fig, axes = plt.subplots(2, 3, figsize=(TEXTWIDTH, 3.15), gridspec_kw={"hspace": 0.16, "wspace": 0.04})
axes = axes.ravel()
axes[0].imshow(bare_full, cmap="gray", vmin=0, vmax=1, extent=extent, interpolation="lanczos")
for lab, y0, y1, col in LINE_BANDS:
    axes[0].axhspan(y0, y1, color=col, alpha=0.15, linewidth=0)
    yl = (y0 + y1) / 2 if y1 - y0 > 100 else y0 - 12      # label above the narrow bottom band
    axes[0].text(extent[1] - 8, yl, lab, color=col, fontsize=6.5, fontweight="bold", ha="right",
                 va="center")
axes[0].set_title("Slide (960×540)", fontsize=8)
axes[1].imshow(crop(mean.reshape(h, w)), cmap="gray", vmin=0, vmax=1, extent=extent, interpolation=INTERP)
axes[1].set_title("Mean image (k = 0)", fontsize=8)
for i in range(4):
    # the sign of an eigenvector is arbitrary: show it so that red = pixels that get
    # darker as the coefficient grows, with mostly red maps
    v = -eigvecs[:, i].reshape(h, w)
    v = v / np.abs(v).max()
    if v.sum() < 0:
        v = -v
    ax = axes[i + 2]
    ax.imshow(bare_full, cmap="gray", vmin=0, vmax=1, extent=extent)
    im = ax.imshow(crop(v), cmap="RdBu_r", vmin=-1, vmax=1, alpha=0.8, extent=extent, interpolation=INTERP)
    ax.set_title(f"PC{i + 1} ({ratio[i]:.1%})", fontsize=8)
for a in axes:
    clean(a)
cb = fig.colorbar(im, ax=axes.tolist(), fraction=0.025, pad=0.02, ticks=[-1, 0, 1])
cb.set_label("Weight / max |weight|  (red = darker)", fontsize=7)
cb.ax.tick_params(labelsize=7)
fig.savefig(FIG_DIR / "pca_eigenvectors.png", bbox_inches="tight")
plt.close(fig)

# 3) two participants: original, k = 10 and the chosen k, one row each, large panels.
#    k = 0 is the mean image (Fig. of the eigenvectors); its MSE is given in the title.
K_FIG = [10, k_opt]
fig, axes = plt.subplots(len(SHOW), 3, figsize=(TEXTWIDTH, 1.62 * len(SHOW)),
                         gridspec_kw={"hspace": 0.14, "wspace": 0.03})
for r, p in enumerate(SHOW):
    e0 = np.mean((images[row[p]] - mean.reshape(h, w)) ** 2)
    print(f"Participant {p}: k = 0 (mean image) MSE {e0:.4f}")
    panels = [(f"Participant {p}, original", images[row[p]], None)] + [
        (f"k = {k}  (MSE {np.mean((images[row[p]] - recon[p, k]) ** 2):.4f})", recon[p, k], 1) for k in K_FIG]
    for c, (title, img, e) in enumerate(panels):
        ax = axes[r, c]
        show(ax, img)
        ax.set_title(title, fontsize=8, pad=2)
        if p == DIFF:
            mark_spots(ax)
        clean(ax)
        if e is None:
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(ORANGE)
                sp.set_linewidth(1.5)
fig.savefig(FIG_DIR / "pca_reconstruction.png", bbox_inches="tight")
plt.close(fig)

# 4) absolute errors for participant DIFF
K_ERR = [0, 10, k_opt]
fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 1.75), gridspec_kw={"wspace": 0.04})
lim = max(err7[k].max() for k in K_ERR)
for ax, k in zip(axes, K_ERR):
    im = ax.imshow(crop(err7[k]), cmap="magma_r", vmin=0, vmax=lim, extent=extent, interpolation=INTERP)
    ax.set_title(f"|x − x̂|, k = {k}" + (" (mean)" if k == 0 else ""), fontsize=8, pad=2)
    mark_spots(ax, color=BLUE)
    clean(ax)
cb = fig.colorbar(im, ax=axes.tolist(), fraction=0.02, pad=0.01)
cb.ax.tick_params(labelsize=7)
fig.savefig(FIG_DIR / "pca_difference.png", bbox_inches="tight")
plt.close(fig)

# 5) (a) MSE vs k with the one-SE rule; (b) held-out error vs compression in bytes
fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.6), gridspec_kw={"wspace": 0.32})
a1.plot(ks, mse_train, color=BLUE, marker="o", markersize=2, linewidth=1.2, label=f"Fitted images (all {n})")
kc = np.arange(K_MAX_CV + 1)
a1.plot(kc, cv_mean, color=ORANGE, marker="o", markersize=2, linewidth=1.2, label="New images (held out)")
a1.fill_between(kc, cv_mean - se5, cv_mean + se5, color=ORANGE, alpha=0.2, linewidth=0)
a1.axhline(thr, color=INK2, linestyle="--", linewidth=0.8)
a1.text(37, thr * 1.04, "best + 1 SE", color=INK2, fontsize=7, va="bottom", ha="right")
a1.plot(k_opt, cv_mean[k_opt], "o", color=INK, markersize=4)
a1.annotate(f"k = {k_opt}", (k_opt, cv_mean[k_opt]), xytext=(-4, 9), textcoords="offset points", fontsize=7,
            ha="right")
a1.set_xlabel("Number of components k")
a1.set_ylabel("MSE (pixels in [0, 1])")
a1.set_title("(a) Error and the one-SE rule", fontsize=8)
a1.legend(frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1, 1.0))
cr = np.array([n * d / bytes_q8(k) for k in kc])
a2.plot(cr, cv_mean, color=ORANGE, marker="o", markersize=2, linewidth=1.2)
for k, col, off in [(k_knee, BLUE, (8, -2)), (k_opt, INK, (8, -2)), (k90, INK2, (8, -11))]:
    a2.plot(cr[k], cv_mean[k], "o", color=col, markersize=5)
    a2.annotate(f"k = {k}  ({cr[k]:.1f}×)", (cr[k], cv_mean[k]), xytext=off, textcoords="offset points",
                fontsize=7, color=col, ha="left" if off[0] > 0 else "right")
a2.set_xscale("log")
a2.set_ylim(0.0079, None)
a2.set_xticks([1, 2, 5, 10, 20, 40])
a2.set_xticklabels(["1", "2", "5", "10", "20", "40"])
a2.set_xlabel("Compression ratio in bytes (8-bit basis)")
a2.set_ylabel("Held-out MSE")
a2.set_title("(b) Quality on new images vs compression", fontsize=8)
for a in (a1, a2):
    a.grid(color=GRID, linewidth=0.7)
    a.set_axisbelow(True)
fig.savefig(FIG_DIR / "pca_mse.png", bbox_inches="tight")
plt.close(fig)

print(f"\nFigures written to {FIG_DIR}")
