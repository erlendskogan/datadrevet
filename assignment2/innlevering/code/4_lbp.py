"""Task 4 - Local Binary Patterns (LBP), basic 8-neighbour method.

Subtasks:
1-2. own LBP function that returns the LBP image (each pixel -> its LBP code)
3-4. normalised histogram of the LBP image, plotted and interpreted
5-7. LBP on four images (regular texture, irregular texture, natural scene, face),
     histograms compared and discussed, plus an illumination experiment

Images (the heatmap dataset contains no texture, scene or face):
  brick     - skimage.data.brick(), top-left 150x150         (regular texture)
  grass     - skimage.data.grass(), top-left 150x150         (irregular texture)
  glacier   - INTEL/glacier/10011.jpg (native 150x150)     (natural scene)
  astronaut - skimage.data.astronaut(), 150x150 face crop  (face)
  noise     - uniform noise 0-255, fixed seed                (reference without structure)
All are 150x150 crops at native resolution (no resampling, so no interpolation
alters the texture), converted to 8-bit grayscale (luma 0.299R + 0.587G + 0.114B).

Bit order: neighbours are read clockwise from the top-left, the first bit is the
most significant, and a neighbour >= centre gives 1 (as in the lecture).

Run:  cd code && ../../../.venv/bin/python 4_lbp.py
"""
import matplotlib
import matplotlib.patches

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage import data

from common import FIG_DIR, INTEL

SIZE = 150
GAMMA = 2.2

BLUE, ORANGE, INK2, GRID, GREY = "#2a78d6", "#e8693a", "#52514e", "#e6e5e1", "#b5b3ae"
RED = "#d62728"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200})

NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
              (1, 1), (1, 0), (1, -1), (0, -1)]   # clockwise from top-left


def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# ---------------------------------------------------------------- subtasks 1-3
def lbp(img, pad_mode="edge"):
    """Basic 8-neighbour LBP. Returns a uint8 image of the same size as img."""
    padded = np.pad(img, 1, mode=pad_mode)
    h, w = img.shape
    centre = padded[1:1 + h, 1:1 + w]
    out = np.zeros((h, w), dtype=np.uint8)
    for bit, (dy, dx) in enumerate(NEIGHBOURS):
        neighbour = padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        out |= (neighbour >= centre).astype(np.uint8) << (7 - bit)
    return out


def lbp_loop(img, pad_mode="edge"):
    """Same definition pixel by pixel, used to verify the vectorised version."""
    padded = np.pad(img, 1, mode=pad_mode)
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            c = padded[y + 1, x + 1]
            value = 0
            for bit, (dy, dx) in enumerate(NEIGHBOURS):
                if padded[y + 1 + dy, x + 1 + dx] >= c:
                    value += 1 << (7 - bit)
            out[y, x] = value
    return out


def lbp_hist(lbp_img):
    """Normalised histogram over the 256 LBP codes (sums to 1)."""
    return np.bincount(lbp_img.ravel(), minlength=256) / lbp_img.size


def chi2(a, b):
    m = (a + b) > 0
    return 0.5 * np.sum((a[m] - b[m]) ** 2 / (a[m] + b[m]))


def entropy(h):
    p = h[h > 0]
    return -(p * np.log2(p)).sum()


def transitions(v):
    bits = [(v >> (7 - i)) & 1 for i in range(8)]
    return sum(bits[i] != bits[(i + 1) % 8] for i in range(8))


UNIFORM = np.array([transitions(v) <= 2 for v in range(256)])   # 58 patterns
ONES = np.array([bin(v).count("1") for v in range(256)])
EDGE = UNIFORM.copy()
EDGE[[0, 255]] = False                                           # uniform edges/corners
# rotation-invariant uniform mapping (riu2, P + 2 = 10 bins): number of ones for
# uniform codes (0..8), bin 9 for all non-uniform codes
RIU2 = np.where(UNIFORM, ONES, 9)


def riu2_hist(h):
    return np.bincount(RIU2, weights=h, minlength=10)


def all_equal(img):
    """True where all eight neighbours equal the centre (perfectly flat 3x3)."""
    padded = np.pad(img, 1, mode="edge")
    h, w = img.shape
    flat = np.ones(img.shape, bool)
    for dy, dx in NEIGHBOURS:
        flat &= padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] == img
    return flat


def ties(img):
    """Number of neighbours exactly equal to the centre, per pixel."""
    padded = np.pad(img, 1, mode="edge")
    h, w = img.shape
    n = np.zeros(img.shape, int)
    for dy, dx in NEIGHBOURS:
        n += padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] == img
    return n


INTERIOR = np.zeros((150, 150), bool)
INTERIOR[1:-1, 1:-1] = True   # tie statistics exclude the border, where edge padding copies the centre


# ---------------------------------------------------------------- images
def to_gray(img):
    """RGB -> 8-bit grayscale (luma). No resampling: the input must already be SIZE x SIZE."""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 3:
        img = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    assert img.shape == (SIZE, SIZE), img.shape
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


IMAGES = {
    "brick": to_gray(data.brick()[:SIZE, :SIZE]),
    "grass": to_gray(data.grass()[:SIZE, :SIZE]),
    "glacier": to_gray(Image.open(INTEL / "glacier" / "10011.jpg").convert("RGB")),
    "astronaut": to_gray(data.astronaut()[45:45 + SIZE, 165:165 + SIZE]),
}
NOISE = np.random.default_rng(0).integers(0, 256, (SIZE, SIZE)).astype(np.uint8)
TITLE = {"brick": "Regular texture: brick", "grass": "Irregular texture: grass",
         "glacier": "Natural scene: glacier", "astronaut": "Face: astronaut"}
NAMES = list(IMAGES)
COLOURS = {"brick": "#7b5fd6", "grass": "#1a9e77", "glacier": BLUE, "astronaut": ORANGE,
           "noise": GREY}

# ---------------------------------------------------------------- checks
section("Subtasks 1-2  Verification of the LBP function")
example = np.array([[255, 253, 220], [220, 149, 118], [128, 113, 118]])
v = lbp(example)[1, 1]
print(f"Lecture example (centre 149): {v:08b} = {v} (expected 11100001 = 225)")
assert v == 225
for name, img in IMAGES.items():
    assert np.array_equal(lbp(img.astype(int)), lbp_loop(img.astype(int))), name
print("Vectorised and pixel-by-pixel versions give identical LBP images for all four images")

section("Padding choice (share of histogram moved relative to interior pixels only)")
border = 1 - (SIZE - 2) ** 2 / SIZE ** 2
print(f"Border pixels: {border:.1%} of a {SIZE}x{SIZE} image")
for name, img in IMAGES.items():
    img = img.astype(int)
    inner = lbp_hist(lbp(img)[1:-1, 1:-1])
    tv = {m: 0.5 * np.abs(lbp_hist(lbp(img, m)) - inner).sum() for m in ("edge", "constant", "reflect")}
    print(f"  {name:<10} edge {tv['edge']:.2%}  zero {tv['constant']:.2%}  reflect {tv['reflect']:.2%}")

# ---------------------------------------------------------------- subtasks 4-7
section("Subtask 6  Pattern groups, entropy and most common patterns")
lbps = {n: lbp(img.astype(int)) for n, img in IMAGES.items()}
hists = {n: lbp_hist(l) for n, l in lbps.items()}
noise_lbp = lbp(NOISE.astype(int))
hists_ref = dict(hists, noise=lbp_hist(noise_lbp))
print(f"{'image':<10} {'255':>6} {'0':>6} {'edge':>6} {'non-u.':>7} {'entropy':>8} {'H(no0/255)':>10} "
      f"{'used':>5} {'flat|255':>9} {'flat/img':>9} {'4 ones':>7} {'1|7 ones':>8} {'tie px':>7}")
for name, h in hists_ref.items():
    img = NOISE if name == "noise" else IMAGES[name]
    l = noise_lbp if name == "noise" else lbps[name]
    flat = all_equal(img.astype(int))
    tie_px = (ties(img.astype(int)) > 0)[INTERIOR].mean()
    flat255 = flat[(l == 255) & INTERIOR].mean()
    flat_img = flat[INTERIOR].mean()
    edge = h[EDGE].sum()
    rest = h.copy()
    rest[[0, 255]] = 0
    rest /= rest.sum()
    print(f"{name:<10} {h[255]:6.1%} {h[0]:6.1%} {edge:6.1%} {h[~UNIFORM].sum():7.1%} "
          f"{entropy(h):8.2f} {entropy(rest):10.2f} {np.count_nonzero(h):5d} "
          f"{flat255:9.1%} {flat_img:9.2%} "
          f"{h[EDGE & (ONES == 4)].sum() / edge:7.1%} "
          f"{h[EDGE & ((ONES == 1) | (ONES == 7))].sum() / edge:8.1%} "
          f"{tie_px:7.1%}")
print(f"(uniform patterns: {UNIFORM.sum()}, non-uniform: {(~UNIFORM).sum()}, max entropy 8 bits)")
print("(flat and tie statistics on interior pixels only; expected tie share for uniform 8-bit "
      f"noise 1 - (255/256)^8 = {1 - (255 / 256) ** 8:.1%})")

print("\nriu2 histogram (bins 0..8 = number of ones in uniform code, 9 = non-uniform), %:")
for name, h in hists_ref.items():
    print(f"  {name:<10} " + " ".join(f"{x * 100:5.1f}" for x in riu2_hist(h)))

print("\nMost common patterns (excluding 0 and 255):")
for name, h in hists.items():
    top = [k for k in np.argsort(h)[::-1] if k not in (0, 255)][:6]
    print(f"  {name:<10} " + ", ".join(f"{k:08b} ({h[k]:.1%})" for k in top))

section("Brick: where do 00111100 and 11000011 occur?")
brick = IMAGES["brick"].astype(float)
gy, gx = np.gradient(brick)
for code in (0b00111100, 0b11000011):
    m = lbps["brick"] == code
    ang = np.degrees(np.arctan2(gy[m], gx[m]))   # image coords: +y points down
    # mean gradient direction (towards brighter), in image coordinates
    mean_dir = np.degrees(np.arctan2(gy[m].mean(), gx[m].mean()))
    print(f"  {code:08b}: {m.mean():.1%} of pixels, mean grey {brick[m].mean():.0f} "
          f"(image mean {brick.mean():.0f}), mean gradient direction {mean_dir:.0f} deg "
          f"(0 = brighter to the right, +90 = brighter below), median |angle| {np.median(np.abs(ang)):.0f}")
# orientation of the mortar lines from the structure tensor on bright pixels
J = np.array([[np.mean(gx * gx), np.mean(gx * gy)], [np.mean(gx * gy), np.mean(gy * gy)]])
w, V = np.linalg.eigh(J)
dom = V[:, -1]
print(f"  dominant gradient direction of the whole brick image: "
      f"{np.degrees(np.arctan2(dom[1], dom[0])):.0f} deg (image coords)")
# tie analysis: bits set by equality rather than by being strictly brighter
for code in (0b00111100, 0b11000011):
    m = lbps["brick"] == code
    print(f"  {code:08b}: share of these pixels with >=1 tied neighbour: "
          f"{(ties(IMAGES['brick'].astype(int))[m & INTERIOR] > 0).mean():.1%}")

section("Subtask 6  Chi-square distance between the histograms")
names_ref = NAMES + ["noise"]
print(" " * 11 + "".join(f"{n:>10}" for n in names_ref))
for a in names_ref:
    print(f"{a:<11}" + "".join(f"{chi2(hists_ref[a], hists_ref[b]):10.3f}" for b in names_ref))

# ---------------------------------------------------------------- illumination
section("Illumination experiment on the face (float control and uint8 re-quantised variants)")
face8 = IMAGES["astronaut"]
face = face8 / 255.0
xx = np.linspace(0, 1, SIZE)[None, :]
yy = np.linspace(0, 1, SIZE)[:, None]
ramp = 1.0 - 0.75 * xx                       # light falls off from 100 % to 25 % left -> right
shadow = np.where(xx + yy > 1.0, 0.35, 1.0)  # hard diagonal shadow, 35 % light
variants = {
    "gamma (float)": face ** GAMMA,
    "gamma (uint8)": np.round(255 * face ** GAMMA).astype(np.uint8),
    "gradient (float)": face * ramp,
    "gradient (uint8)": np.round(255 * face * ramp).astype(np.uint8),
    "shadow (uint8)": np.round(255 * face * shadow).astype(np.uint8),
}
base_lbp = lbp(face8.astype(int))
base_gray = np.bincount(face8.ravel(), minlength=256) / face8.size
dark_region = face8 < 64
print(f"Original mean grey {face8.mean():.0f}; pixels with grey < 64: {dark_region.mean():.1%}")
print(f"Reference: chi2 glacier-astronaut = {chi2(hists['glacier'], hists['astronaut']):.3f}")
results = {}
for name, img in variants.items():
    if img.dtype == np.uint8:
        l = lbp(img.astype(int))
        g8 = img
    else:
        l = lbp(img)
        g8 = np.round(255 * img).astype(np.uint8)
    changed = l != base_lbp
    gray_c = chi2(base_gray, np.bincount(g8.ravel(), minlength=256) / g8.size)
    lbp_c = chi2(lbp_hist(base_lbp), lbp_hist(l))
    # changed codes that coincide with a change in the number of exact ties
    tie_change = (ties(g8.astype(int)) != ties(face8.astype(int))) | ~INTERIOR
    results[name] = (img, changed, gray_c, lbp_c)
    extra = ""
    if name == "shadow (uint8)":
        # pixels whose 3x3 window straddles the shadow boundary
        s = np.pad(shadow, 1, mode="edge")
        straddle = np.zeros_like(changed)
        for dy, dx in NEIGHBOURS:
            straddle |= s[1 + dy:1 + dy + SIZE, 1 + dx:1 + dx + SIZE] != shadow
        extra = (f", boundary pixels {straddle.mean():.1%} of image, of which changed "
                 f"{changed[straddle].mean():.0%}; changed inside shadow "
                 f"{changed[(shadow < 1) & ~straddle].mean():.1%}, in light {changed[(shadow == 1) & ~straddle].mean():.1%}")
    print(f"  {name:<17} mean {np.asarray(g8).mean():5.1f}  gray chi2 {gray_c:.3f}  LBP chi2 {lbp_c:.4f}  "
          f"changed codes {changed.mean():5.1%}  (dark <64: {changed[dark_region].mean():5.1%}, "
          f"bright: {changed[~dark_region].mean():5.1%})  "
          f"changed & tie-count changed {(changed & tie_change).sum() / max(changed.sum(), 1):.0%}"
          f"  distinct grey levels {len(np.unique(g8))}" + extra)
print(f"  original distinct grey levels {len(np.unique(face8))}")
has_tie = (ties(face8.astype(int)) > 0) & INTERIOR
no_tie = ~has_tie & INTERIOR
for name in ("gradient (float)", "gradient (uint8)"):
    changed = results[name][1]
    print(f"  {name}: changed among pixels with >=1 tied neighbour {changed[has_tie].mean():.0%} "
          f"({has_tie[INTERIOR].mean():.0%} of the interior), among pixels without ties {changed[no_tie].mean():.0%}")

# ---------------------------------------------------------------- figures
k = np.arange(256)

# 1a) Originals, LBP images (grey = code value) and a map of two pattern types (edges, code 255)
GROUPS = [("other codes", "#e6e5e1"), ("4 ones: straight edge", "#2a78d6"),
          ("code 255: no darker neighbour", "#222222")]
GROUP_OF = np.where(UNIFORM & (ONES == 4), 1, np.where(np.arange(256) == 255, 2, 0))
group_cmap = matplotlib.colors.ListedColormap([c for _, c in GROUPS])
fig, axes = plt.subplots(3, 4, figsize=(6.3, 5.6))
for c, name in enumerate(NAMES):
    axes[0, c].imshow(IMAGES[name], cmap="gray", vmin=0, vmax=255)
    axes[0, c].set_title(TITLE[name].replace(": ", ":\n"), fontsize=8, loc="left")
    axes[1, c].imshow(lbps[name], cmap="gray", vmin=0, vmax=255)
    axes[2, c].imshow(GROUP_OF[lbps[name]], cmap=group_cmap, vmin=-0.5, vmax=2.5, interpolation="nearest")
axes[0, 0].set_ylabel("original", fontsize=8)
axes[1, 0].set_ylabel("LBP image (code)", fontsize=8)
axes[2, 0].set_ylabel("pattern type", fontsize=8)
for a in axes.ravel():
    a.set_xticks([])
    a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(True)
        sp.set_color(GRID)
handles = [matplotlib.patches.Patch(color=c, label=l) for l, c in GROUPS]
fig.legend(handles=handles, frameon=False, fontsize=8, ncol=3, loc="lower center")
fig.tight_layout(h_pad=0.4, w_pad=0.5, rect=(0, 0.04, 1, 1))
fig.savefig(FIG_DIR / "lbp_overview.png")
plt.close(fig)

# 1b) The 256-bin histograms on a common linear axis; bars above YMAX are clipped and
#     annotated, and the most common codes (those discussed in the text) are labelled
YMAX = 7.0
fig, axes = plt.subplots(4, 1, figsize=(6.3, 6.0), sharex=True)
for ax, name in zip(axes, NAMES):
    h = hists[name] * 100
    ax.bar(k[~UNIFORM], np.minimum(h[~UNIFORM], YMAX), width=1, color=GREY, label="non-uniform (198 codes)")
    ax.bar(k[UNIFORM], np.minimum(h[UNIFORM], YMAX), width=1, color=BLUE,
           label="uniform (58 codes)")
    ax.set_ylim(0, YMAX * 1.2)
    ax.set_xlim(-3, 258)
    ax.set_yticks([0, 2, 4, 6])
    ax.set_ylabel("share (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(TITLE[name], fontsize=8.5, loc="left", pad=2)
    # clipped bars
    for c in np.flatnonzero(h > YMAX):
        ax.set_title(f"bar {c} clipped: {h[c]:.1f}%", fontsize=8, loc="right", color=RED, pad=2)
        ax.plot([c], [YMAX * 1.03], marker="v", color=RED, markersize=4)
    # up to two most common other codes (>= 2 %), at least 35 bins apart so labels do not collide
    picked = []
    for c in np.argsort(h)[::-1]:
        if c in (0, 255) or h[c] > YMAX or any(abs(c - p) < 35 for p in picked) or h[c] < 2.0:
            continue
        picked.append(c)
        if len(picked) == 2:
            break
    for c in picked:
        # label above the bar with a white box and a leader line, shifted inwards near the ends
        tx = c + 22 if c < 30 else (c - 28 if c > 225 else c)
        ty = min(h[c] + 1.0, YMAX + 0.2)
        ax.annotate(f"{c:08b}", xy=(c, h[c]), xytext=(tx, ty), textcoords="data", ha="center",
                    va="bottom", fontsize=7.5, color=INK2,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=0, shrinkB=1))
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=7.5, ncol=2,
           loc="upper right", bbox_to_anchor=(0.99, 1.0))
axes[-1].set_xticks([0, 32, 64, 96, 128, 160, 192, 224, 255])
axes[-1].set_xlabel("LBP code")
fig.tight_layout(h_pad=0.5, rect=(0, 0, 1, 0.97))
fig.savefig(FIG_DIR / "lbp_histograms.png")
plt.close(fig)

# 2) riu2 overlay: directly comparable across images
fig, ax = plt.subplots(figsize=(6.3, 2.35))
series = NAMES + ["noise"]
wbar = 0.16
labels = {"brick": "brick", "grass": "grass", "glacier": "glacier", "astronaut": "face",
          "noise": "noise (ref.)"}
for i, n in enumerate(series):
    r = riu2_hist(hists_ref[n]) * 100
    ax.bar(np.arange(10) + (i - 2) * wbar, r, width=wbar, color=COLOURS[n], label=labels[n],
           hatch="///" if n == "noise" else None, edgecolor="white" if n == "noise" else None,
           linewidth=0)
ax.set_xticks(range(10), ["0\n(code 0)", "1", "2", "3", "4\n(edge)", "5", "6", "7",
                          "8\n(255)", "non-\nunif."])
ax.set_xlabel("number of ones in the uniform pattern", labelpad=2)
ax.set_ylabel("share of pixels (%)")
ax.grid(axis="y", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.tight_layout()
fig.savefig(FIG_DIR / "lbp_comparison.png")
plt.close(fig)

# 3) Illumination: modified images and maps of changed LBP codes
show = ["gamma (uint8)", "gradient (uint8)", "shadow (uint8)"]
heads = {"gamma (uint8)": f"Gamma {GAMMA}", "gradient (uint8)": "Light gradient",
         "shadow (uint8)": "Hard shadow"}
fig, axes = plt.subplots(2, 4, figsize=(6.3, 3.8))
axes[0, 0].imshow(face8, cmap="gray", vmin=0, vmax=255)
axes[0, 0].set_title("Original", fontsize=8, loc="left")
axes[1, 0].imshow(face8 < 64, cmap="Greys", vmin=0, vmax=1.6)
axes[1, 0].set_title("Dark pixels (< 64)", fontsize=7.5, loc="left")
for j, name in enumerate(show, start=1):
    img, changed, gray_c, lbp_c = results[name]
    axes[0, j].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0, j].set_title(f"{heads[name]} ($\\chi^2_{{grey}}$ {gray_c:.2f})", fontsize=7.5, loc="left")
    rgb = np.dstack([face8 / 255 * 0.55 + 0.45] * 3)
    rgb[changed] = matplotlib.colors.to_rgb(RED)
    axes[1, j].imshow(rgb)
    axes[1, j].set_title(f"{changed.mean():.1%} changed ($\\chi^2_{{LBP}}$ {lbp_c:.3f})",
                         fontsize=7.5, loc="left")
for a in axes.ravel():
    a.set_xticks([])
    a.set_yticks([])
fig.tight_layout(h_pad=1.2, w_pad=0.4)
fig.savefig(FIG_DIR / "lbp_illumination.png")
plt.close(fig)

print(f"\nFigures saved to {FIG_DIR}")
