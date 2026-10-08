"""Task 3 - HOG features (Histogram of Oriented Gradients).

Subtasks:
1. compute HOG with skimage.feature.hog
2. apply it to at least three images, both simple and complex scenes
3. show the original, the gradient image and the HOG image
4. compare the descriptors and discuss cell size, block size and number of bins

Images: HOG may be applied to any images, so we combine one heatmap from the
dataset with three standard images from skimage.data:
  horse     - white silhouette on a black background (simple scene)
  heatmap   - slide hm20, participant 0: slide text with fixation blobs
  camera    - grayscale photograph with one subject (medium)
  astronaut - colour photograph with many objects and textures (complex scene)
All images are 256x256 so that the descriptors have the same length and can be
compared element by element. The photographs are cropped to a square and
resized; the heatmaps are cropped to a 256x256 region at native resolution
(rows 64-320, columns 32-288: code lines and fixations), so the text is kept.

Angle convention in printouts and figures: 0 degrees = horizontal gradient
(vertical edge), 90 degrees = vertical gradient (horizontal edge).

In:  heatmap-performance/hm20, hm30 (via common.py) and skimage.data
Out: figures/hog_*.png
Run: cd code && ../../../.venv/bin/python 3_hog.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb
from PIL import Image
from scipy import ndimage
from skimage import color, data, draw, exposure, transform
from skimage.feature import hog

from common import FIG_DIR, HEATMAPS, heatmap_path

SIZE = 256
DEFAULT = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")
FLAT = 0.01          # cells with mean |G| below this count as "flat"

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200})


def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def prepare(img, box=None):
    """RGB/grayscale -> grayscale in [0, 1], cropped to a square and resized to SIZE x SIZE."""
    img = np.asarray(img)
    if img.ndim == 3:
        img = color.rgb2gray(img[..., :3])
    img = img.astype(np.float64)
    if img.max() > 1:
        img /= 255
    if box is None:                                   # centre square
        h, w = img.shape
        s = min(h, w)
        box = ((h - s) // 2, (w - s) // 2, s)
    r, c, s = box
    img = img[r:r + s, c:c + s]
    return transform.resize(img, (SIZE, SIZE), anti_aliasing=True)


def heatmap(slide, participant):
    return np.asarray(Image.open(heatmap_path(f"hm{slide}", participant)).convert("RGB"))


def gradients(img):
    """Centred difference [-1, 0, 1] as in HOG. Returns |G| and the unsigned angle in [0, 180)."""
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = img[:, 2:] - img[:, :-2]
    gy[1:-1, :] = img[:-2, :] - img[2:, :]           # up minus down -> y points up
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180
    return mag, ang


def orientation_hist(mag, ang, bins=9):
    """Gradient magnitude summed per orientation bin over the whole image, normalised to sum 1."""
    h, _ = np.histogram(ang, bins=bins, range=(0, 180), weights=mag)
    return h / h.sum()


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def hog_vec(img, **kw):
    return hog(img, **{**DEFAULT, **kw})


def show_hog(h, gamma=0.5):
    """Brighten a HOG visualisation: stretch so the 99.5th percentile of the drawn lines is
    white, then apply a gamma < 1 so that weak bins stay visible."""
    hi = np.percentile(h[h > 0], 99.5) if np.any(h > 0) else 1
    return exposure.rescale_intensity(h, in_range=(0, hi), out_range=(0, 1)) ** gamma


def overlay(gray, h, colour=(1.0, 0.85, 0.1)):
    """HOG stars (stretched per panel) in colour on top of the dimmed grayscale image."""
    a = show_hog(h)[..., None]
    return np.clip((0.25 * gray[..., None]) * (1 - a) + a * np.array(colour), 0, 1)


def raw_cells(img, c=8, bins=9):
    """Cell histograms without any normalisation, built directly from the gradients.
    Shape (n_cells, n_cells, bins)."""
    mag, ang = gradients(img)
    # bins follow skimage's convention (row axis pointing down), i.e. the mirrored angle,
    # so that the histograms can be drawn with the same star layout as skimage
    b = np.minimum((((180 - ang) % 180) / (180 / bins)).astype(int), bins - 1)
    cell = np.arange(SIZE) // c
    n = SIZE // c
    idx = (cell[:, None] * n + cell[None, :]) * bins + b
    return np.bincount(idx.ravel(), weights=mag.ravel(), minlength=n * n * bins).reshape(n, n, bins)


def normalised_cells(img, block=2):
    """Per-cell histograms after block normalisation: each cell's 9 values averaged over
    all the blocks that contain it. Shape (n_cells, n_cells, 9)."""
    blocks = hog(img, feature_vector=False, **{**DEFAULT, "cells_per_block": (block, block)})
    nby, nbx = blocks.shape[:2]
    n = nby + block - 1
    acc = np.zeros((n, n, blocks.shape[-1]))
    cnt = np.zeros((n, n, 1))
    for a in range(block):
        for b in range(block):
            acc[a:a + nby, b:b + nbx] += blocks[:, :, a, b]
            cnt[a:a + nby, b:b + nbx] += 1
    return acc / cnt


def draw_stars(cells, c=8):
    """Star visualisation of cell histograms, drawn exactly as skimage.feature.hog does."""
    n_r, n_c, bins = cells.shape
    radius = c // 2 - 1
    mid = np.pi * (np.arange(bins) + 0.5) / bins
    dr, dc = radius * np.sin(mid), radius * np.cos(mid)
    out = np.zeros((n_r * c, n_c * c))
    for r in range(n_r):
        for q in range(n_c):
            cr, cc = r * c + c // 2, q * c + c // 2
            for o in range(bins):
                rr, ccs = draw.line(int(cr - dc[o]), int(cc + dr[o]), int(cr + dc[o]), int(cc - dr[o]))
                out[rr, ccs] += cells[r, q, o]
    return out


def render_hog(img, c=8, bins=9, k=3):
    """HOG visualisation for print: the same stars as skimage, drawn from the unnormalised
    cell histograms at k times the resolution and two display pixels thick."""
    stars = draw_stars(raw_cells(img, c, bins), c * k)
    return ndimage.grey_dilation(stars, size=(2, 2))


def full_hog(img, k=4):
    """Full-image HOG for print: drawn at k x resolution with 3-pixel lines, stretched so the
    97th percentile of the drawn lines is white, then gamma 0.45 to lift weak bins."""
    stars = ndimage.grey_dilation(draw_stars(raw_cells(img), 8 * k), size=(3, 3))
    hi = np.percentile(stars[stars > 0], 97)
    return np.clip(stars / hi, 0, 1) ** 0.45


def overlay_up(gray, h, k, colour=(1.0, 0.85, 0.1)):
    """Overlay for an upsampled star image h (k times the size of gray)."""
    return overlay(np.kron(gray, np.ones((k, k))), h, colour)


# ================================ Images ====================================
# Heatmaps: a 256x256 crop at native resolution (no resizing), so the slide text keeps its
# original stroke width. Rows 64-320, columns 32-288 hold the code lines and most fixations.
HM_BOX = (64, 32, SIZE)
IMAGES = {
    "horse": prepare(1 - data.horse().astype(float), box=(0, 72, 328)),  # bool, True = background
    "heatmap": prepare(heatmap(20, 0), box=HM_BOX),
    "camera": prepare(data.camera()),
    "astronaut": prepare(data.astronaut()),
}
# Extra heatmaps for the similarity analysis: two other participants on the same slide and one other slide
EXTRA = {
    "hm20/7": prepare(heatmap(20, 7), box=HM_BOX),
    "hm20/23": prepare(heatmap(20, 23), box=HM_BOX),
    "hm30/0": prepare(heatmap(30, 0), box=HM_BOX),
}

# ===================== Subtasks 1-3: HOG for each image =====================
section("Subtasks 1-3  HOG with default parameters (9 bins, 8x8 cells, 2x2 blocks, L2-Hys)")
results = {}
print(f"{'image':<11} {'length':>7} {'mean |G|':>9} {'flat cells':>11} {'entropy bit':>12} "
      f"{'dominant':>9} {'+-10 of 0/90 %':>15}")
for name, img in IMAGES.items():
    features, hog_img = hog(img, visualize=True, **DEFAULT)
    mag, ang = gradients(img)
    c = DEFAULT["pixels_per_cell"][0]
    cell_energy = mag.reshape(SIZE // c, c, SIZE // c, c).mean(axis=(1, 3))
    oh = orientation_hist(mag, ang)
    entropy = -np.sum(oh[oh > 0] * np.log2(oh[oh > 0]))
    # share of gradient energy whose PER-PIXEL angle is within +-10 degrees of 0/180 or 90
    near_axis = np.sum(mag[(ang < 10) | (ang >= 170) | ((ang >= 80) & (ang < 100))]) / mag.sum()
    flat = np.mean(cell_energy < FLAT)
    results[name] = dict(features=features, hog_img=hog_img, mag=mag, ang=ang, oh=oh, flat=flat)
    print(f"{name:<11} {features.size:>7,} {mag.mean():>9.4f} {flat:>10.0%} "
          f"{entropy:>12.2f} {np.argmax(oh) * 20:>6}-{np.argmax(oh) * 20 + 20:<3}"
          f"{near_axis * 100:>14.1f}")
print(f"(max entropy with 9 bins: log2(9) = {np.log2(9):.2f} bit; a uniform distribution "
      f"puts 2/9 = 22 % within +-10 deg of 0/90)")

# Complexity labels ranked by the share of flat cells (more flat cells = simpler scene)
order = sorted(IMAGES, key=lambda n: -results[n]["flat"])
TAGS = ["simple", "medium", "medium", "complex"]
NICE = {"horse": "Horse", "heatmap": "Heatmap", "camera": "Camera", "astronaut": "Astronaut"}
LABEL = {n: f"{NICE[n]} ({TAGS[i]})" for i, n in enumerate(order)}
print("Ranking by flat-cell share:", ", ".join(f"{LABEL[n]} {results[n]['flat']:.0%}" for n in order))

section("Global orientation profile (share of gradient energy per 20-degree bin)")
print(f"{'image':<11} " + " ".join(f"{b * 20:>3}-{b * 20 + 20:<3}" for b in range(9)))
for name, r in results.items():
    print(f"{name:<11} " + " ".join(f"{v * 100:>6.1f}%" for v in r["oh"]))

# ====================== Subtask 4: comparing descriptors ====================
section("Subtask 4  Cosine similarity between descriptors (default parameters)")
vecs = {n: results[n]["features"] for n in IMAGES}
vecs.update({n: hog_vec(img) for n, img in EXTRA.items()})
names = list(vecs)
S = np.array([[cosine(vecs[a], vecs[b]) for b in names] for a in names])
print(" " * 11 + " ".join(f"{n:>9}" for n in names))
for n, row in zip(names, S):
    print(f"{n:<11}" + " ".join(f"{v:>9.3f}" for v in row))
hm20 = [names.index(n) for n in ("heatmap", "hm20/7", "hm20/23")]
same = [S[a, b] for i, a in enumerate(hm20) for b in hm20[i + 1:]]
other = S[names.index("hm30/0"), :4]
print(f"\nSame slide, other participants: {min(same):.3f}-{max(same):.3f}. "
      f"Other slide (hm30/0) vs hm20 heatmaps: "
      f"{S[names.index('hm30/0'), [1, 4, 5]].min():.3f}-{S[names.index('hm30/0'), [1, 4, 5]].max():.3f}. "
      f"Mean between the four subjects: "
      f"{np.mean([S[i, j] for i in range(4) for j in range(4) if i < j]):.3f}. "
      f"Horse vs others max: {S[0, 1:4].max():.3f}")

# ================= Subtask 4: parameters, one at a time =====================
# Robustness: cosine similarity between the descriptor of an image and of a modified
# copy. Measured on ROB_SET = the four images + one heatmap from each of the slides
# below (16 images); higher = more robust.
# Discrimination: a same-class vs different-class test on the heatmap dataset. We take
# N_PART participants on each of N_SLIDE random slides; pairs from the same slide are
# "same class", pairs from different slides "different class". We report the mean
# similarity of both groups and d' = (mean_same - mean_diff) / pooled SD; higher d' =
# the descriptor separates slides better.
# Shadow: the left half gets 10 % brightness, with a smooth 6 px transition around the
# middle so the transition does not create a new sharp edge.
shadow = np.tile(0.1 + 0.9 / (1 + np.exp(-(np.arange(SIZE) - SIZE / 2) / 6)), (SIZE, 1))
N_SLIDE, N_PART = 12, 8
rng = np.random.default_rng(0)
SLIDES = sorted(rng.choice(np.arange(1, 56), N_SLIDE, replace=False))


def participants(slide):
    """Participant numbers that exist for a slide (the numbering differs slightly between slides)."""
    files = (HEATMAPS / f"hm{slide}").glob("Heat Map (*).png")
    return sorted(int(f.stem.split("(")[1].rstrip(")")) for f in files)


HM = [(sl, p, prepare(heatmap(sl, p), box=HM_BOX))
      for sl in SLIDES for p in sorted(rng.choice(participants(sl), N_PART, replace=False))]
hm_slide = np.array([sl for sl, _, _ in HM])
iu = np.triu_indices(len(HM), 1)
same_mask = hm_slide[iu[0]] == hm_slide[iu[1]]
ROB_SET = dict(IMAGES)
ROB_SET.update({f"hm{sl}/{p}": im for k, (sl, p, im) in enumerate(HM) if k % N_PART == 0})
print(f"Discrimination set: slides {', '.join(f'hm{x}' for x in SLIDES)}, {N_PART} participants each "
      f"-> {same_mask.sum()} same-slide and {(~same_mask).sum()} different-slide pairs. "
      f"Robustness set: {len(ROB_SET)} images.")


def variants(img):
    return {
        "shift": transform.warp(img, transform.AffineTransform(translation=(4, 3)), mode="reflect"),
        "rot": transform.rotate(img, 10, mode="reflect"),
        "light": img * shadow,
    }


VARIANTS = {n: variants(img) for n, img in ROB_SET.items()}


def evaluate(fn):
    base = {n: fn(img) for n, img in ROB_SET.items()}
    rob = {k: np.array([cosine(base[n], fn(VARIANTS[n][k])) for n in ROB_SET])
           for k in ("shift", "rot", "light")}
    X = np.array([fn(im) for _, _, im in HM])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    sims = (X @ X.T)[iu]
    s_same, s_diff = sims[same_mask], sims[~same_mask]
    dprime = (s_same.mean() - s_diff.mean()) / np.sqrt((s_same.var() + s_diff.var()) / 2)
    return base["camera"].size, rob, s_same.mean(), s_diff.mean(), dprime


SWEEP = ([("pixels_per_cell", (p, p)) for p in (4, 8, 16, 32)]
         + [("cells_per_block", "none")]
         + [("cells_per_block", (b, b)) for b in (1, 2, 3, 4)]
         + [("block_norm", n) for n in ("L1", "L2", "L2-Hys")]
         + [("orientations", o) for o in (3, 6, 9, 12, 18)])
section("Subtask 4  Parameters varied one at a time around the default")
print("shift = moved (4, 3) px, rot = rotated 10 degrees, light = left half in shadow (10 %); "
      "robustness = mean (SD) over the robustness set")
print(f"{'parameter':<16} {'value':>7} {'length':>8} {'shift':>12} {'rot':>12} {'light':>12} "
      f"{'same':>6} {'diff':>6} {'d prime':>8}")
ROB, TEX = {}, []
for key, val in SWEEP:
    if val == "none":                                 # raw cell histograms, no block normalisation
        length, rob, ms, md, dp = evaluate(lambda im: raw_cells(im).ravel())
    else:
        length, rob, ms, md, dp = evaluate(lambda im: hog_vec(im, **{key: val}))
    v = val[0] if isinstance(val, tuple) else val
    ROB[(key, v)] = rob
    TEX.append(f"{v} & {length:,} & " + " & ".join(f"{rob[k].mean():.2f}" for k in ("shift", "rot", "light"))
               + f" & {ms:.2f} & {md:.2f} & {dp:.2f} \\\\")
    print(f"{key:<16} {str(v):>7} {length:>8,} "
          + " ".join(f"{rob[k].mean():>6.3f} ({rob[k].std():.2f})" for k in ("shift", "rot", "light"))
          + f" {ms:>6.3f} {md:>6.3f} {dp:>8.2f}")


def paired(a, b, k):
    """How often setting b beats setting a on test k, over the robustness set."""
    d = ROB[b][k] - ROB[a][k]
    return f"{b[1]} vs {a[1]} ({k}): mean diff {d.mean():+.3f}, b higher in {np.sum(d > 0)}/{d.size} images"


print("\nTable rows (LaTeX):\n" + "\n".join(TEX))
print("\nPaired comparisons over the robustness set:")
for a, b, k in [(("cells_per_block", "none"), ("cells_per_block", 2), "light"),
                (("cells_per_block", 1), ("cells_per_block", 2), "light"),
                (("cells_per_block", 2), ("cells_per_block", 4), "light"),
                (("cells_per_block", 1), ("cells_per_block", 4), "shift"),
                (("cells_per_block", 1), ("cells_per_block", 4), "rot"),
                (("block_norm", "L2"), ("block_norm", "L2-Hys"), "shift"),
                (("block_norm", "L2"), ("block_norm", "L2-Hys"), "rot"),
                (("block_norm", "L2"), ("block_norm", "L2-Hys"), "light"),
                (("block_norm", "L1"), ("block_norm", "L2-Hys"), "shift"),
                (("block_norm", "L1"), ("block_norm", "L2-Hys"), "rot"),
                (("orientations", 9), ("orientations", 18), "rot"),
                (("orientations", 9), ("orientations", 18), "light")]:
    print("  " + paired(a, b, k))

# Effect of block normalisation on the shadowed camera image, per half
cam, cam_sh = IMAGES["camera"], VARIANTS["camera"]["light"]
raw, raw_sh = raw_cells(cam), raw_cells(cam_sh)
nrm, nrm_sh = normalised_cells(cam), normalised_cells(cam_sh)
half = raw.shape[1] // 2
print("\nCamera, shadowed copy: total cell energy shadow/original (left half | right half)")
for lab, a, b in (("raw", raw, raw_sh), ("2x2 L2-Hys", nrm, nrm_sh)):
    print(f"  {lab:<11} {b[:, :half - 2].sum() / a[:, :half - 2].sum():.2f} | "
          f"{b[:, half + 2:].sum() / a[:, half + 2:].sum():.2f}")
# Example cell: the strongest cell in the shadowed (left) half, away from the transition
strength = raw[:, :half - 2].sum(axis=2)
er, ec = np.unravel_index(np.argmax(strength), strength.shape)
print(f"Example cell (row {er}, col {ec}): raw sum orig {raw[er, ec].sum():.2f} vs shadow "
      f"{raw_sh[er, ec].sum():.2f}; normalised sum orig {nrm[er, ec].sum():.3f} vs shadow "
      f"{nrm_sh[er, ec].sum():.3f}")

# ================================ Figures ===================================
W = 6.0   # inches = text width of the report, so 8 pt in the figure is 8 pt on paper

K = 3              # display upsampling of the star images
CROPS = {           # 128x128 regions (multiples of 32) shown enlarged in the HOG column
    "horse": (slice(0, 128), slice(128, 256)),        # head and neck
    "camera": (slice(32, 160), slice(64, 192)),       # head and camera
    "heatmap": (slice(32, 160), slice(64, 192)),      # fixation blobs over two text lines
    "astronaut": (slice(0, 128), slice(64, 192)),     # face
}


def up(crop, k):
    return tuple(slice(sl.start * k, sl.stop * k) for sl in crop)


def hog_panel(img, crop, k=K, **kw):
    """Enlarged HOG of one region: yellow stars over the dimmed image."""
    return overlay_up(img[crop], render_hog(img, k=k, **kw)[up(crop, k)], k)


# 1) Overview: original (with the zoom box), |G|, direction, the full HOG image and a zoom
#    of the HOG image on the boxed region
fig = plt.figure(figsize=(W, 5.35))
gs = fig.add_gridspec(len(IMAGES) + 1, 5, height_ratios=[1] * len(IMAGES) + [0.08],
                      hspace=0.08, wspace=0.04, left=0.06, right=0.995, top=0.965, bottom=0.05)
for r, name in enumerate(order):
    img, res = IMAGES[name], results[name]
    m = res["mag"]
    mn = np.clip(m / np.percentile(m, 99), 0, 1)
    hsv = np.stack([res["ang"] / 180, np.ones_like(m), mn], axis=-1)
    panels = [(img, "gray"), (mn, "gray"), (hsv_to_rgb(hsv), None),
              (full_hog(img), "gray"), (hog_panel(img, CROPS[name]), None)]
    for c, (im, cmap) in enumerate(panels):
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(im, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        if c == 0:
            ax.set_ylabel(LABEL[name].replace(" (", "\n("), fontsize=8)
        if c in (0, 3):                               # mark the zoom box
            cr, k = CROPS[name], (1 if c == 0 else K)
            ax.add_patch(plt.Rectangle((cr[1].start * k - 0.5, cr[0].start * k - 0.5), 128 * k, 128 * k,
                                       fill=False, ec="#f2c200", lw=1.2))
        if r == 0:
            ax.set_title(["Original", "|G|", "Direction", "HOG image", "HOG, zoom on box"][c], fontsize=8)
cax = fig.add_subplot(gs[-1, 2])
cax.imshow(hsv_to_rgb(np.stack([np.tile(np.linspace(0, 1, 256), (8, 1)), np.ones((8, 256)),
                                np.ones((8, 256))], axis=-1)), aspect="auto", extent=(0, 180, 0, 1))
cax.set_yticks([])
cax.set_xticks([0, 90, 180], ["0°", "90°", "180°"], fontsize=7)
cax.tick_params(length=2, pad=1)
fig.savefig(FIG_DIR / "hog_overview.png")
plt.close(fig)

# 2) Global orientation profile + similarity matrix
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw=dict(width_ratios=[1.1, 1]))
x = np.arange(9)
wbar = 0.2
cols = ["#0b0b0b", "#2a78d6", "#e3862b", "#6aa84f"]
for i, name in enumerate(order):
    a1.bar(x + (i - 1.5) * wbar, results[name]["oh"] * 100, width=wbar, color=cols[i], label=LABEL[name])
a1.set_xticks(x, [f"{b * 20}–{b * 20 + 20}" for b in x], rotation=45, fontsize=7)
a1.set_xlabel("Gradient orientation (degrees)")
a1.set_ylabel("Share of gradient energy (%)")
a1.axhline(100 / 9, color=INK2, linestyle="--", linewidth=0.8)
a1.legend(frameon=False, fontsize=7, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0),
          columnspacing=1.0, handlelength=1.2)
a1.grid(axis="y", color=GRID, linewidth=0.8)
a1.set_axisbelow(True)
short = ["horse", "heatmap", "camera", "astro.", "hm20/7", "hm20/23", "hm30/0"]
a2.imshow(S, cmap="Blues", vmin=0, vmax=1)
a2.set_xticks(range(len(names)), short, rotation=45, fontsize=7)
a2.set_yticks(range(len(names)), short, fontsize=7)
for i in range(len(names)):
    for j in range(len(names)):
        a2.text(j, i, f"{S[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=7,
                color="white" if S[i, j] > 0.6 else INK)
a2.set_title("Cosine similarity of HOG descriptors", fontsize=8)
a2.spines[:].set_visible(False)
fig.tight_layout()
fig.savefig(FIG_DIR / "hog_comparison.png")
plt.close(fig)

# 3) Parameters visually (one figure): cell size on the camera head and on a heatmap region
#    with blobs and text, and number of bins on the camera head. Crops start on multiples
#    of 32 so that all cell sizes align with them.
KP = 4
CAM_CROP = (slice(32, 96), slice(96, 160))
HM_CROP = (slice(64, 160), slice(96, 192))
rows = [("camera", CAM_CROP, "c", (4, 8, 32), "Camera, cells {}×{}"),
        ("heatmap", HM_CROP, "c", (4, 8, 32), "Heatmap, cells {}×{}"),
        ("camera", CAM_CROP, "bins", (3, 9, 18), "Camera, {} bins")]
fig, axes = plt.subplots(3, 3, figsize=(W, 6.25), gridspec_kw=dict(wspace=0.03, hspace=0.08),
                         layout="constrained")
for r, (name, crop, key, vals, fmt) in enumerate(rows):
    for c, v in enumerate(vals):
        axes[r, c].imshow(hog_panel(IMAGES[name], crop, k=KP, **{key: v}))
        axes[r, c].set_title(fmt.format(v, v), fontsize=8)
        axes[r, c].axis("off")
fig.savefig(FIG_DIR / "hog_parameters.png")
plt.close(fig)

# 4) Block normalisation: shadowed camera, a 96x96 region across the shadow edge,
#    unnormalised cell histograms vs cell histograms after 2x2 L2-Hys
BN_CROP = (slice(64, 160), slice(80, 176))


def stars_up(cells, k=K):
    return ndimage.grey_dilation(draw_stars(cells, 8 * k), size=(2, 2))


fig = plt.figure(figsize=(W, 2.25))
gs = fig.add_gridspec(1, 2, wspace=0.04, left=0.005, right=0.64, top=0.9, bottom=0.03)
for c, (cells, t) in enumerate([(raw_sh, "No normalisation"), (nrm_sh, "2×2 blocks, L2-Hys")]):
    ax = fig.add_subplot(gs[c])
    ax.imshow(overlay_up(cam_sh[BN_CROP], stars_up(cells)[up(BN_CROP, K)], K))
    ax.set_title(t, fontsize=8)
    ax.axis("off")
    ax.add_patch(plt.Rectangle(((ec * 8 - BN_CROP[1].start) * K - 0.5, (er * 8 - BN_CROP[0].start) * K - 0.5),
                               8 * K, 8 * K, fill=False, ec="#e3862b", lw=1.5))
    ax.axvline((128 - BN_CROP[1].start) * K, color="white", lw=0.8, ls=":")
ax = fig.add_axes([0.81, 0.3, 0.18, 0.58])
labs = ["raw, orig.", "raw, shadow", "L2-Hys, orig.", "L2-Hys, shadow"]
vals = [1.0, raw_sh[er, ec].sum() / raw[er, ec].sum(), 1.0, nrm_sh[er, ec].sum() / nrm[er, ec].sum()]
ax.barh(range(4), vals, color=["#9b9a96", "#0b0b0b", "#9fc3ee", "#2a78d6"])
for i, v in enumerate(vals):
    ax.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=7)
ax.set_yticks(range(4), labs, fontsize=7)
ax.invert_yaxis()
ax.set_xlim(0, 1.35)
ax.set_title("Marked cell", fontsize=8)
ax.set_xlabel("Sum of marked cell\n(relative to original)", fontsize=7)
ax.tick_params(labelsize=7)
fig.savefig(FIG_DIR / "hog_blocknorm.png")
plt.close(fig)

print(f"\nFigures saved to {FIG_DIR}/")
