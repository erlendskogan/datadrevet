"""Blob and contour detection on the heatmap-performance dataset (IT3212 Assignment 2).

Run from this folder:  ../../../.venv/bin/python 5_blob_contour.py

Inputs : all heatmaps of slides hm20, hm1 and hm30 (120 images) from common.HEATMAPS.
Outputs: figures blob_*.png / contour_*.png / fig_*.png in common.FIG_DIR, and in this folder
         results_per_image.csv  (one row per image: blob and contour statistics)
         results_blobs.csv      (one row per detected blob)
         results_contours.csv   (one row per detected contour)
         results_stats.json     (every number quoted in the report)
"""
import json
import math
import os
import pickle
import re
import time
from multiprocessing import Pool

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import blob_dog, blob_doh, blob_log

from common import CODE_DIR, FIG_DIR, HEATMAPS

SLIDES = ["hm20", "hm1", "hm30"]
SLIDE_COLOURS = {"hm20": "#2a78d6", "hm1": "#eb6834", "hm30": "#1baf7a"}
EXAMPLES = [("hm20", 5), ("hm1", 3), ("hm30", 7)]
W, H = 960, 540
SCALE = 0.5                  # blob detection runs at half resolution
EMPTY_HEAT = 0.3             # images whose maximum heat is below this have no heat spots
TITLE_Y = 55                 # rows above this belong to the slide title bar
BLOB = dict(min_sigma=4, max_sigma=40, num_sigma=13, threshold=0.1, overlap=0.5)
CAP20 = dict(BLOB, max_sigma=20)        # only max_sigma changed, for the cap-rate comparison
CONT = dict(T=100, blur=7, min_area=200, open_size=5)

BLOB_SWEEP = dict(threshold=[0.02, 0.05, 0.1, 0.2, 0.3, 0.5], min_sigma=[1, 2, 4, 8],
                  max_sigma=[6, 10, 20, 40, 60], num_sigma=[2, 5, 13, 25],
                  overlap=[0.0, 0.5, 0.9, 1.0])
T_SWEEP = list(range(10, 250, 10))
BLUR_SWEEP = [1, 7, 15, 31]
OPEN_SWEEP = [1, 3, 5, 9, 15]
AREA_SWEEP = [0, 50, 200, 1000, 3000]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False})
OUTLINE = [pe.withStroke(linewidth=2.5, foreground="white")]


# ============================================================ loading and preprocessing
def image_files():
    """All (slide, participant, path) triples, sorted by participant number."""
    out = []
    for s in SLIDES:
        files = (HEATMAPS / s).glob("Heat Map (*).png")
        for f in sorted(files, key=lambda f: int(re.search(r"\((\d+)\)", f.name).group(1))):
            out.append((s, int(re.search(r"\((\d+)\)", f.name).group(1)), f))
    if not out:
        raise SystemExit(f"No heatmaps found in {HEATMAPS}")
    return out


def load(slide, participant):
    return cv2.imread(str(HEATMAPS / slide / f"Heat Map ({participant}).png"))


def heat_channel(bgr):
    """Heat in [0, 1]: red 1, green 0.5, blue 0, scaled by saturation (white and grey give 0)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float64)
    hue, sat = hsv[..., 0], hsv[..., 1] / 255.0
    hue = np.where(hue > 150, 0, hue)          # red wraps around the hue circle
    return (np.clip((120 - hue) / 120, 0, 1) * sat).astype(np.float32)


def preprocess(bgr, open_size=CONT["open_size"]):
    heat = heat_channel(bgr)
    if open_size > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
        heat = cv2.morphologyEx(heat, cv2.MORPH_OPEN, k)
    return heat


def half(img):
    return cv2.resize(img, (int(img.shape[1] * SCALE), int(img.shape[0] * SCALE)),
                      interpolation=cv2.INTER_AREA)


# ============================================================ blob detection
def to_full(b):
    """(row, col, sigma) at half resolution -> x, y, r (full-resolution px), sigma (half res)."""
    if len(b) == 0:
        return np.zeros((0, 4))
    return np.column_stack([b[:, 1] / SCALE, b[:, 0] / SCALE, b[:, 2] * math.sqrt(2) / SCALE, b[:, 2]])


def detect_blobs(heat, **kw):
    p = dict(BLOB, **kw)
    return to_full(blob_log(half(heat), **p))


def disk_overlap(d, r1, r2):
    """Intersection area of two circles divided by the area of the smaller one."""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return 1.0
    a1 = r1 ** 2 * math.acos(np.clip((d ** 2 + r1 ** 2 - r2 ** 2) / (2 * d * r1), -1, 1))
    a2 = r2 ** 2 * math.acos(np.clip((d ** 2 + r2 ** 2 - r1 ** 2) / (2 * d * r2), -1, 1))
    a3 = 0.5 * math.sqrt(max((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2), 0))
    return (a1 + a2 - a3) / (math.pi * min(r1, r2) ** 2)


def own_log(img, min_sigma, max_sigma, num_sigma, threshold, overlap):
    """Own LoG blob detector: scale-normalised Laplacian scale space + 3-D maxima + pruning."""
    sigmas = np.linspace(min_sigma, max_sigma, num_sigma)
    cube = np.stack([-s ** 2 * ndi.gaussian_laplace(img, s) for s in sigmas], axis=-1)
    peaks = (cube == ndi.maximum_filter(cube, size=3, mode="nearest")) & (cube > threshold)
    rows, cols, k = np.nonzero(peaks)
    blobs = np.column_stack([rows, cols, sigmas[k]]).astype(float)
    # prune: of two blobs that overlap more than `overlap`, drop the smaller one
    keep = np.ones(len(blobs), bool)
    for i in range(len(blobs)):
        for j in range(i + 1, len(blobs)):
            if not (keep[i] and keep[j]):
                continue
            (y1, x1, s1), (y2, x2, s2) = blobs[i], blobs[j]
            d = math.hypot(x1 - x2, y1 - y2)
            if disk_overlap(d, s1 * math.sqrt(2), s2 * math.sqrt(2)) > overlap:
                keep[j if s1 > s2 else i] = False
    return blobs[keep]


def match_share(ref, other):
    """Share of blobs in `ref` with a blob in `other` closer than half the ref radius."""
    if len(ref) == 0:
        return np.nan
    if len(other) == 0:
        return 0.0
    d = np.hypot(ref[:, None, 0] - other[None, :, 0], ref[:, None, 1] - other[None, :, 1])
    return float((d.min(1) < 0.5 * ref[:, 2]).mean())


# ============================================================ contour detection
def detect_contours(heat, T=CONT["T"], blur=CONT["blur"], min_area=CONT["min_area"],
                    mode=cv2.RETR_EXTERNAL):
    heat8 = (heat * 255).astype(np.uint8)
    if blur > 1:
        heat8 = cv2.GaussianBlur(heat8, (blur, blur), 0)
    _, binary = cv2.threshold(heat8, T, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, mode, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    return sorted(contours, key=cv2.contourArea, reverse=True), binary


def contour_table(contours):
    rows = []
    for i, c in enumerate(contours):
        area, per = cv2.contourArea(c), cv2.arcLength(c, True)
        M = cv2.moments(c)
        x, y, w, h = cv2.boundingRect(c)
        rows.append(dict(id=i, area=area, perimeter=per, cx=M["m10"] / max(M["m00"], 1e-9),
                         cy=M["m01"] / max(M["m00"], 1e-9),
                         circularity=4 * np.pi * area / per ** 2 if per > 0 else np.nan,
                         aspect=max(w, h) / max(min(w, h), 1)))
    return pd.DataFrame(rows, columns=["id", "area", "perimeter", "cx", "cy", "circularity", "aspect"])


def blobs_per_contour(contours, blobs):
    counts, outside = np.zeros(len(contours), dtype=int), 0
    for x, y, r, _ in blobs:
        hits = [i for i, c in enumerate(contours)
                if cv2.pointPolygonTest(c, (float(x), float(y)), False) >= 0]
        if hits:
            counts[hits[0]] += 1
        else:
            outside += 1
    return counts, outside


# ============================================================ per-image analysis (parallel)
def analyse(args):
    slide, n, path = args
    bgr = cv2.imread(str(path))
    heat = preprocess(bgr)
    r = dict(slide=slide, participant=n, max_heat=float(heat.max()))
    b = detect_blobs(heat)
    b_old = detect_blobs(heat, **CAP20)
    cs, _ = detect_contours(heat)
    ct = contour_table(cs)
    inside, outside = blobs_per_contour(cs, b)
    r.update(n_blobs=len(b), mean_r=b[:, 2].mean() if len(b) else np.nan,
             max_r=b[:, 2].max() if len(b) else np.nan, min_r=b[:, 2].min() if len(b) else np.nan,
             median_r=float(np.median(b[:, 2])) if len(b) else np.nan,
             mean_x=b[:, 0].mean() if len(b) else np.nan, mean_y=b[:, 1].mean() if len(b) else np.nan,
             max_at_cap=bool(len(b) and np.isclose(b[:, 3].max(), BLOB["max_sigma"])),
             old_max_at_cap=bool(len(b_old) and np.isclose(b_old[:, 3].max(), CAP20["max_sigma"])),
             old_n_blobs=len(b_old),
             n_contours=len(cs), total_area=float(ct.area.sum()),
             mean_area=float(ct.area.mean()) if len(cs) else np.nan,
             mean_perimeter=float(ct.perimeter.mean()) if len(cs) else np.nan,
             mean_circularity=float(ct.circularity.mean()) if len(cs) else np.nan,
             contours_one_blob=int((inside == 1).sum()), blobs_outside=outside)
    # LoG on the inverted grey image (no heat channel): how many blobs, and how many not on heat
    gi = detect_blobs(1 - cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255)
    on_heat = [heat[min(int(y), H - 1), min(int(x), W - 1)] >= 0.1 for x, y, _, _ in gi]
    r.update(grey_n=len(gi), grey_off_heat=int(len(gi) - sum(on_heat)))
    # own LoG, DoG, DoH
    small = half(heat)
    own = to_full(own_log(small, **BLOB))
    r.update(own_n=len(own), own_match=match_share(b, own), own_match_rev=match_share(own, b))
    # candidates before pruning (overlap = 1 disables pruning in both implementations)
    a1, b1 = blob_log(small, **dict(BLOB, overlap=1.0)), own_log(small, **dict(BLOB, overlap=1.0))
    r["own_unpruned_same"] = bool(len(a1) == len(b1) and np.allclose(
        np.array(sorted(map(tuple, a1))), np.array(sorted(map(tuple, b1)))))
    dog = to_full(blob_dog(small, min_sigma=4, max_sigma=40, threshold=0.1, overlap=0.5))
    doh = to_full(blob_doh(small, min_sigma=4, max_sigma=40, num_sigma=13, threshold=0.01, overlap=0.5))
    r.update(dog_n=len(dog), doh_n=len(doh), dog_match=match_share(b, dog), doh_match=match_share(b, doh))
    # blob parameter sweeps (one parameter at a time)
    for p, vals in BLOB_SWEEP.items():
        for v in vals:
            r[f"blob_{p}_{v}"] = len(detect_blobs(heat, **{p: v}))
    # contour sweeps
    heat8 = cv2.GaussianBlur((heat * 255).astype(np.uint8), (CONT["blur"], CONT["blur"]), 0)
    for T in T_SWEEP:
        c, _ = detect_contours(heat, T=T)
        r[f"T_{T}_n"] = len(c)
        r[f"T_{T}_area"] = float(sum(cv2.contourArea(x) for x in c))
    for bl in BLUR_SWEEP:
        c, _ = detect_contours(heat, blur=bl)
        t = contour_table(c)
        r[f"blur_{bl}_n"], r[f"blur_{bl}_area"] = len(c), float(t.area.sum())
        r[f"blur_{bl}_circ"] = float(t.circularity.mean()) if len(c) else np.nan
    for o in OPEN_SWEEP:
        c, _ = detect_contours(preprocess(bgr, open_size=o))
        t = contour_table(c)
        r[f"open_{o}_n"] = len(c)
        r[f"open_{o}_title"] = int((t.cy < TITLE_Y).sum())
        r[f"open_{o}_area"] = float(t.area.sum())
        r[f"open_{o}_circ"] = float(t.circularity.mean()) if len(c) else np.nan
    for m in AREA_SWEEP:
        c = detect_contours(heat, min_area=m)[0]
        t = contour_table(c)
        r[f"minarea_{m}_n"], r[f"minarea_{m}_area"] = len(c), float(t.area.sum())
        r[f"minarea_{m}_circ"] = float(t.circularity.mean()) if len(c) else np.nan
    otsu_T, _ = cv2.threshold(heat8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    co, _ = detect_contours(heat, T=int(otsu_T))
    r.update(otsu_T=float(otsu_T), otsu_n=len(co), otsu_area=float(sum(cv2.contourArea(x) for x in co)),
             tree_n=len(detect_contours(heat, mode=cv2.RETR_TREE)[0]))
    blobs = [dict(slide=slide, participant=n, blob=i, x=x, y=y, radius=rr, area=np.pi * rr ** 2)
             for i, (x, y, rr, _) in enumerate(b)]
    ct.insert(0, "participant", n); ct.insert(0, "slide", slide)
    ct["blobs_inside"] = inside
    return r, blobs, ct


def cap_rates(args):
    """Is the largest blob of the image at the cap, for max_sigma = 10, 20 and 40?"""
    heat = preprocess(cv2.imread(str(args[2])))
    out = {}
    for ms in (10, 20, 40):
        b = detect_blobs(heat, max_sigma=ms)
        out[ms] = bool(len(b) and np.isclose(b[:, 3].max(), ms))
    return out


# ============================================================ synthetic heatmaps with known fixations
# A clean slide (hm20, participant 18, no eye-tracking data) is overlaid with Gaussian fixation kernels
# whose weights play the role of fixation durations. The summed map is clipped at 1 (saturated red
# plateaus), coloured blue -> green -> yellow -> red and alpha-blended over the slide like the real data.
N_SYNTH = 100                 # seeds 0-49: tuning half, 50-99: held-out test half
N_ANISO = 50                  # extra test set with elongated fixations (seeds 100-149)
ANISO = (26, 10)              # kernel std along / across the text line for the elongated set
GT_LEVEL = 0.5                # ground-truth attention region: summed fixation map >= 0.5
KERNEL = 16                   # standard deviation of one fixation kernel (px)
MATCH_TOL = 25                # a detected blob centre within 25 px of a fixation is a hit
STOPS = np.array([[0, 0, 0, 255], [0.35, 0, 140, 0], [0.6, 0, 200, 0], [0.8, 255, 255, 0],
                  [0.95, 255, 0, 0], [1.0, 255, 0, 0]], float)
T_SYNTH = [30, 50, 75, 100, 150, 200]
_BG = {}


def background():
    if "bg" not in _BG:
        bg = load("hm20", 18)
        dark = (cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)[:, 40:700] < 120).sum(1) > 15
        rows = np.nonzero(dark)[0]
        rows = rows[(rows > 70) & (rows < 530)]
        lines, start = [], rows[0]
        for a, b in zip(rows[:-1], rows[1:]):
            if b - a > 3:
                lines.append((start + a) / 2); start = b
        lines.append((start + rows[-1]) / 2)
        _BG["bg"], _BG["lines"] = bg, np.array(lines)
    return _BG["bg"], _BG["lines"]


def synth_scene(seed):
    """Random fixations: 1-3 reading sequences along text lines plus 2-6 isolated fixations."""
    rng = np.random.default_rng(seed)
    _, lines = background()
    fix = []
    for _ in range(rng.integers(1, 4)):
        y, x = rng.choice(lines), rng.uniform(60, 450)
        for _ in range(rng.integers(2, 6)):
            fix.append((x, y + rng.normal(0, 3), rng.lognormal(np.log(0.9), 0.7)))
            x += rng.uniform(35, 80)
    for _ in range(rng.integers(2, 7)):
        fix.append((rng.uniform(60, 800), rng.choice(lines), rng.lognormal(np.log(0.9), 0.7)))
    return np.array(fix)


def render(fix, kernel=(KERNEL, KERNEL), return_map=False):
    bg, _ = background()
    yy, xx = np.mgrid[:H, :W]
    Hm = np.zeros((H, W))
    sx, sy = kernel
    for x, y, w in fix:
        Hm += w * np.exp(-(xx - x) ** 2 / (2 * sx ** 2) - (yy - y) ** 2 / (2 * sy ** 2))
    v = np.clip(Hm, 0, 1)
    col = np.stack([np.interp(v, STOPS[:, 0], STOPS[:, k]) for k in (3, 2, 1)], -1)   # BGR
    alpha = np.interp(v, [0, 0.02, 0.15, 0.3, 1], [0, 0.15, 0.35, 0.79, 0.79])[..., None]
    img = (alpha * col + (1 - alpha) * bg).astype(np.uint8)
    return (img, Hm) if return_map else img


def iou(mask, gt):
    u = (mask | gt).sum()
    return float((mask & gt).sum() / u) if u else np.nan


def blob_mask(blobs):
    m = np.zeros((H, W), np.uint8)
    for x, y, r, _ in blobs:
        cv2.circle(m, (int(round(x)), int(round(y))), int(round(r)), 1, -1)
    return m.astype(bool)


def contour_mask(contours):
    m = np.zeros((H, W), np.uint8)
    cv2.drawContours(m, contours, -1, 1, -1)
    return m.astype(bool)


def blob_hits(blobs, fix):
    """One-to-one matching of blob centres to fixations within MATCH_TOL (Hungarian)."""
    from scipy.optimize import linear_sum_assignment
    hit = np.zeros(len(fix), bool)
    if len(blobs) == 0:
        return 0, hit
    d = np.hypot(blobs[:, None, 0] - fix[None, :, 0], blobs[:, None, 1] - fix[None, :, 1])
    r, c = linear_sum_assignment(np.where(d <= MATCH_TOL, d, 1e6))
    ok = d[r, c] <= MATCH_TOL
    hit[c[ok]] = True
    return int(ok.sum()), hit


def contour_hits(contours, fix):
    inside = np.array([[cv2.pointPolygonTest(c, (float(x), float(y)), False) >= 0 for c in contours]
                       for x, y, _ in fix]).reshape(len(fix), len(contours))
    return inside.any(1), inside.any(0)


def analyse_synth(seed):
    aniso = seed >= N_SYNTH
    fix = synth_scene(seed)
    img, Hm = render(fix, ANISO if aniso else (KERNEL, KERNEL), return_map=True)
    heat = preprocess(img)
    gt = Hm >= GT_LEVEL
    r = dict(seed=seed, n_fix=len(fix), aniso=aniso)
    for p, vals in BLOB_SWEEP.items():
        for v in vals:
            b = detect_blobs(heat, **{p: v})
            tp, hit = blob_hits(b, fix)
            r[f"blob_{p}_{v}"] = (tp, len(b))
            r[f"iou_{p}_{v}"] = iou(blob_mask(b), gt)
            if p == "threshold" and v == BLOB["threshold"]:
                r["blob_hit"] = hit
    for T in T_SYNTH:
        c, _ = detect_contours(heat, T=T)
        fin, cgood = contour_hits(c, fix)
        r[f"T_{T}"] = (int(fin.sum()), len(c), int(cgood.sum()))
        r[f"iou_T_{T}"] = iou(contour_mask(c), gt)
        if T == CONT["T"]:
            r["cont_hit"] = fin
    r["weights"] = fix[:, 2]
    return r


# ============================================================ drawing helpers
def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def show(ax, bgr, crop=None):
    x0, y0, x1, y1 = crop or (0, 0, W, H)
    ax.imshow(rgb(bgr))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.5); s.set_color("0.5")


def draw_blobs(ax, blobs, numbers=True, cap=BLOB["max_sigma"], lw=1.2, fs=8):
    for i, (x, y, r, s) in enumerate(blobs):
        capped = np.isclose(s, cap)
        ax.add_patch(plt.Circle((x, y), r, fill=False, lw=lw, color="magenta" if capped else "black"))
        if numbers:
            ax.text(x + 0.71 * r + 2, y - 0.71 * r - 2, str(i), ha="left", va="bottom", fontsize=fs,
                    fontweight="bold", path_effects=OUTLINE, clip_on=True)


# qualitative contour palette without red, yellow and green (they vanish in the heatmap)
PALETTE = ["#0047ff", "#ff8c00", "#00e5ff", "#000000", "#8000c0", "#ff9ad5",
           "#8b4513", "#007a7a", "#b090ff", "#8a8a00", "#555555", "#ffffff"]
PALETTE_NAMES = ["blue", "orange", "cyan", "black", "purple", "pink", "brown", "dark teal",
                 "lavender", "olive", "dark grey", "white"]


def draw_contours(ax, contours, numbers=True, lw=2.8, fs=8.5):
    for i, c in enumerate(contours):
        col = PALETTE[i % len(PALETTE)]
        edge = "0.25" if col == "#ffffff" else "white"
        pts = np.vstack([c[:, 0, :], c[:1, 0, :]])
        ax.plot(pts[:, 0], pts[:, 1], color=col, lw=lw, solid_joinstyle="round",
                path_effects=[pe.Stroke(linewidth=lw + 1.0, foreground=edge), pe.Normal()])
        if numbers:
            top = c[c[:, 0, 1].argmin(), 0]
            ax.text(top[0], top[1] - 4, str(i), ha="center", va="bottom", fontsize=fs,
                    fontweight="bold", path_effects=OUTLINE, clip_on=True)


def crop_box(heat, margin=30):
    ys, xs = np.nonzero(heat > 0.15)
    return (max(xs.min() - margin, 0), max(ys.min() - margin, 0),
            min(xs.max() + margin, W), min(ys.max() + margin, H))


def save(fig, name):
    fig.savefig(FIG_DIR / name, dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def example_figure(name, draw):
    """hm20 at full width on top, the hm1 and hm30 crops side by side below."""
    (s0, n0) = EXAMPLES[0]
    fig, ax = plt.subplots(figsize=(6.5, 6.5 * H / W))
    im = load(s0, n0); show(ax, im); draw(ax, im, s0, n0, "(a)")
    save(fig, f"{name}_a.png")
    ims = [load(s, n) for s, n in EXAMPLES[1:]]
    crops = [crop_box(preprocess(ims[0]), 20), (20, 60, 340, 300)]      # hm30: tight crop around the spot
    asp = [(c[2] - c[0]) / (c[3] - c[1]) for c in crops]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 6.5 / sum(asp) + 0.25),
                             gridspec_kw=dict(width_ratios=asp, wspace=0.03))
    for ax, im, c, (s, n), tag in zip(axes, ims, crops, EXAMPLES[1:], ["(b)", "(c)"]):
        show(ax, im, c); draw(ax, im, s, n, tag)
    save(fig, f"{name}_bc.png")


APPENDIX_HEAD = r"""\begin{table}[p]
    \centering
    \small
    \setlength{\tabcolsep}{4pt}
    \begin{tabular}{rrrrrrrrrrrr}
        \toprule
        & \multicolumn{7}{c}{Blobs} & \multicolumn{4}{c}{Contours} \\
        \cmidrule(lr){2-8}\cmidrule(lr){9-12}
        P & $n$ & mean $r$ & min $r$ & max $r$ & mean area & mean $x$ & mean $y$ & $n$ & mean area & mean perim. & cover (\%) \\
        \midrule
"""


# ============================================================ main
def main():
    stats = {}
    files = image_files()
    t0 = time.perf_counter()
    cache = os.environ.get("BLOB_CONTOUR_CACHE")      # optional pickle to speed up figure tweaking
    if cache and os.path.exists(cache):
        res, syn = pickle.load(open(cache, "rb"))
    else:
        with Pool() as pool:
            res = pool.map(analyse, files)
            syn = pool.map(analyse_synth, range(N_SYNTH + N_ANISO))
        if cache:
            pickle.dump((res, syn), open(cache, "wb"))
    stats["analysis_time_s"] = round(time.perf_counter() - t0, 1)
    df = pd.DataFrame([r for r, _, _ in res])
    blobs = pd.DataFrame([b for _, bl, _ in res for b in bl])
    conts = pd.concat([c for _, _, c in res if len(c)], ignore_index=True)
    df["coverage_pct"] = 100 * df.total_area / (W * H)
    base_cols = [c for c in df.columns if not re.match(r"(blob|T|blur|open|minarea)_", c)]
    df[base_cols].round(3).to_csv(CODE_DIR / "results_per_image.csv", index=False)
    blobs.round(1).to_csv(CODE_DIR / "results_blobs.csv", index=False)
    conts.round(3).to_csv(CODE_DIR / "results_contours.csv", index=False)

    ne = df[df.max_heat >= EMPTY_HEAT].copy()
    keys = set(zip(ne.slide, ne.participant))
    blobs_ne = blobs[[k in keys for k in zip(blobs.slide, blobs.participant)]]
    conts_ne = conts[[k in keys for k in zip(conts.slide, conts.participant)]]
    stats["n_images"] = len(df)
    stats["empty"] = df[df.max_heat < EMPTY_HEAT][["slide", "participant"]].to_dict("records")
    stats["n_nonempty"] = len(ne)

    # ---------------- per-slide summaries
    def per_slide(g):
        return pd.Series(dict(
            images=len(g), blobs_mean=g.n_blobs.mean(), blobs_sd=g.n_blobs.std(),
            blobs_min=g.n_blobs.min(), blobs_max=g.n_blobs.max(), r_mean=g.mean_r.mean(),
            x_mean=g.mean_x.mean(), y_mean=g.mean_y.mean(), cap_share=g.max_at_cap.mean(),
            cont_mean=g.n_contours.mean(), cont_sd=g.n_contours.std(), cont_min=g.n_contours.min(),
            cont_max=g.n_contours.max(), area_mean=g.total_area.mean(), cov_mean=g.coverage_pct.mean(),
            per_mean=g.mean_perimeter.mean(), circ_mean=g.mean_circularity.mean()))
    summ = pd.DataFrame({s: per_slide(ne[ne.slide == s]) for s in SLIDES}).T
    summ.loc["all"] = per_slide(ne)
    stats["summary"] = summ.round(4).reset_index().to_dict("records")
    stats["radius_values"] = sorted(blobs_ne.radius.round(1).unique().tolist())
    stats["cap"] = dict(new=float(ne.max_at_cap.mean()), old=float(ne.old_max_at_cap.mean()),
                        old_mean_blobs=float(ne.old_n_blobs.mean()), new_mean_blobs=float(ne.n_blobs.mean()))
    stats["blob_radius_quantiles"] = blobs_ne.radius.quantile([0.1, 0.5, 0.9]).round(1).tolist()
    stats["contour_circ_by_area"] = dict(
        small=float(conts_ne[conts_ne.area < 5000].circularity.mean()),
        large=float(conts_ne[conts_ne.area >= 15000].circularity.mean()),
        corr_logarea_circ=float(np.corrcoef(np.log(conts_ne.area), conts_ne.circularity)[0, 1]),
        share_circ_ge_075=float((conts_ne.circularity >= 0.75).mean()))

    # ---------------- own LoG / DoG / DoH over all images
    stats["own_log"] = dict(same_count=int((ne.own_n == ne.n_blobs).sum()),
                            unpruned_same=int(ne.own_unpruned_same.sum()),
                            match=float(ne.own_match.mean()), match_rev=float(ne.own_match_rev.mean()),
                            own_mean=float(ne.own_n.mean()))
    stats["dog_doh"] = dict(dog_mean=float(ne.dog_n.mean()), doh_mean=float(ne.doh_n.mean()),
                            dog_match=float(ne.dog_match.mean()), doh_match=float(ne.doh_match.mean()))

    # ---------------- comparison statistics
    stats["compare"] = dict(
        corr_counts=float(np.corrcoef(ne.n_blobs, ne.n_contours)[0, 1]),
        corr_blobs_area=float(np.corrcoef(ne.n_blobs, ne.total_area)[0, 1]),
        ratio=float(ne.n_blobs.sum() / ne.n_contours.sum()),
        one_blob_share=float(ne.contours_one_blob.sum() / ne.n_contours.sum()),
        outside_share=float(ne.blobs_outside.sum() / ne.n_blobs.sum()))

    # ---------------- sweeps over all non-empty images
    stats["blob_sweep"] = {p: [dict(value=v, mean=float(ne[f"blob_{p}_{v}"].mean()),
                                    sd=float(ne[f"blob_{p}_{v}"].std())) for v in vals]
                           for p, vals in BLOB_SWEEP.items()}
    cs = {}
    for name, vals, key in [("blur", BLUR_SWEEP, "blur"), ("open", OPEN_SWEEP, "open"),
                            ("min_area", AREA_SWEEP, "minarea")]:
        cs[name] = []
        for v in vals:
            d = dict(value=v, mean=float(ne[f"{key}_{v}_n"].mean()), sd=float(ne[f"{key}_{v}_n"].std()))
            if name == "blur":
                d.update(area=float(ne[f"blur_{v}_area"].mean()), circ=float(ne[f"blur_{v}_circ"].mean()))
            if name == "open":
                d.update(title=float(ne[f"open_{v}_title"].mean()), area=float(ne[f"open_{v}_area"].mean()))
            cs[name].append(d)
    stats["contour_sweep"] = cs
    stats["T_sweep_all"] = [dict(T=T, n=float(ne[f"T_{T}_n"].mean()), sd=float(ne[f"T_{T}_n"].std()),
                                 area=float(ne[f"T_{T}_area"].mean())) for T in T_SWEEP]
    stats["otsu"] = dict(mean=float(ne.otsu_T.mean()), sd=float(ne.otsu_T.std()),
                         min=float(ne.otsu_T.min()), max=float(ne.otsu_T.max()),
                         n_mean=float(ne.otsu_n.mean()), n_fixed=float(ne.n_contours.mean()),
                         area_ratio=float((ne.otsu_area / ne.total_area).mean()),
                         same_count=int((ne.otsu_n == ne.n_contours).sum()),
                         corr=float(np.corrcoef(ne.otsu_n, ne.n_contours)[0, 1]),
                         by_slide={s: float(ne[ne.slide == s].otsu_T.mean()) for s in SLIDES})
    stats["retr_tree_same"] = int((ne.tree_n == ne.n_contours).sum())

    # ---------------- example image hm20 participant 5
    bgr = load(*EXAMPLES[0])
    heat_raw = heat_channel(bgr)
    heat = preprocess(bgr)
    ex = df[(df.slide == "hm20") & (df.participant == 5)].iloc[0]
    stats["example_row"] = {k: (v.item() if hasattr(v, "item") else v) for k, v in ex.items()}
    gray_inv = 1 - cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    b_gray = detect_blobs(gray_inv)
    b_heat = detect_blobs(heat)
    stats["pre"] = dict(blobs_gray_inv=len(b_gray), blobs_heat_raw=len(detect_blobs(heat_raw)),
                        blobs_heat=len(b_heat), title_max_raw=float(heat_raw[:TITLE_Y].max()),
                        title_max_open=float(heat[:TITLE_Y].max()), heat_max=float(heat.max()))
    b_noopen = detect_blobs(heat_raw, min_sigma=1)
    stats["min_sigma1_no_opening"] = dict(n=len(b_noopen), title=int((b_noopen[:, 1] < TITLE_Y).sum()))

    # timings on the example (sequential)
    def timed(f, reps=3):
        t = time.perf_counter()
        for _ in range(reps):
            out = f()
        return out, (time.perf_counter() - t) / reps
    small = half(heat)
    own_b, t_own = timed(lambda: own_log(small, **BLOB))
    lib_b, t_log = timed(lambda: blob_log(small, **BLOB))
    dog_b, t_dog = timed(lambda: blob_dog(small, min_sigma=4, max_sigma=40, threshold=0.1, overlap=0.5))
    doh_b, t_doh = timed(lambda: blob_doh(small, min_sigma=4, max_sigma=40, num_sigma=13,
                                          threshold=0.01, overlap=0.5))
    full_b, t_full = timed(lambda: blob_log(heat, **dict(BLOB, min_sigma=8, max_sigma=80)), reps=1)
    _, t_cont = timed(lambda: detect_contours(heat), reps=20)
    own_f, lib_f = to_full(own_b), to_full(lib_b)
    d = np.hypot(lib_f[:, None, 0] - own_f[None, :, 0], lib_f[:, None, 1] - own_f[None, :, 1])
    stats["methods_example"] = dict(
        log_n=len(lib_b), own_n=len(own_b), own_max_dist=float(d.min(1).max()) if len(own_f) else None,
        own_same_sigma=bool(len(own_b) == len(lib_b) and np.allclose(
            np.sort(own_b[:, 2]), np.sort(lib_b[:, 2]))),
        dog_n=len(dog_b), doh_n=len(doh_b), t_log=t_log, t_own=t_own, t_dog=t_dog, t_doh=t_doh,
        full_n=len(full_b), t_full=t_full, t_contour=t_cont)
    stats["example_sweep"] = {p: [dict(value=v, n=int(ex[f"blob_{p}_{v}"])) for v in vals]
                              for p, vals in BLOB_SWEEP.items()}

    # per-blob and per-contour tables of the three examples
    stats["example_blobs"], stats["example_contours"] = {}, {}
    for s, n in EXAMPLES:
        tb = blobs[(blobs.slide == s) & (blobs.participant == n)]
        stats["example_blobs"][f"{s}_{n}"] = tb[["blob", "x", "y", "radius", "area"]].round(1).to_dict("records")
        tc = conts[(conts.slide == s) & (conts.participant == n)]
        stats["example_contours"][f"{s}_{n}"] = tc.drop(columns=["slide", "participant"]).round(2).to_dict("records")
    stats["example_contour_sweep"] = dict(
        blur={bl: int(ex[f"blur_{bl}_n"]) for bl in BLUR_SWEEP},
        open={o: int(ex[f"open_{o}_n"]) for o in OPEN_SWEEP},
        open_title={o: int(ex[f"open_{o}_title"]) for o in OPEN_SWEEP},
        min_area={m: int(ex[f"minarea_{m}_n"]) for m in AREA_SWEEP},
        T={T: int(ex[f"T_{T}_n"]) for T in T_SWEEP}, otsu_T=float(ex.otsu_T), otsu_n=int(ex.otsu_n))
    heat8 = cv2.GaussianBlur((heat * 255).astype(np.uint8), (7, 7), 0)
    stats["max_value_blur"] = int(heat8.max())

    # ============================================================ figures
    # --- preprocessing (crop: title and the first code lines)
    pc = (0, 0, 640, 360)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.0), gridspec_kw=dict(wspace=0.04))
    show(axes[0], bgr, pc); draw_blobs(axes[0], b_gray, numbers=False, lw=1.1)
    axes[0].set_title(f"(a) LoG on inverted grey: {len(b_gray)} blobs")
    for ax, img, t in [(axes[1], heat, "(b) Heat channel after 5x5 opening")]:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1); ax.set_xlim(pc[0], pc[2]); ax.set_ylim(pc[3], pc[1])
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t)
    save(fig, "fig_preprocessing.png")

    # --- blobs on the three examples
    def draw_b(ax, im, s, n, tag):
        b = detect_blobs(preprocess(im))
        draw_blobs(ax, b)
        ax.set_title(f"{tag} {s}, participant {n}: {len(b)} blobs", fontsize=9)
    example_figure("blob_examples", draw_b)

    # --- contours on the three examples
    def draw_c(ax, im, s, n, tag):
        c, _ = detect_contours(preprocess(im))
        draw_contours(ax, c)
        ax.set_title(f"{tag} {s}, participant {n}: {len(c)} contour{'' if len(c) == 1 else 's'}", fontsize=9)
    example_figure("contour_examples", draw_c)

    # --- dataset-wide blob statistics
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.6), gridspec_kw=dict(hspace=0.5, wspace=0.28))
    for s in SLIDES:
        d = ne[ne.slide == s]; col = SLIDE_COLOURS[s]
        axes[0, 0].plot(d.participant, d.n_blobs, "o", ms=4, color=col, label=s)
        off = {"hm20": -0.25, "hm1": 0, "hm30": 0.25}[s]
        axes[0, 1].plot(d.participant + off, d.mean_r, "o", ms=4, color=col, label=s)
        axes[0, 1].plot(d.participant + off, d.max_r, "^", ms=4, mfc="none", mec=col, mew=0.9)
        bs = blobs_ne[blobs_ne.slide == s]
        axes[1, 0].hist(bs.radius, bins=np.arange(5, 125, 8.5), histtype="step", lw=1.8, color=col,
                        weights=np.full(len(bs), 1 / len(bs)), label=s)
        axes[1, 1].scatter(bs.x, bs.y, s=4, color=col, alpha=0.3, lw=0)
        axes[1, 1].scatter(d.mean_x, d.mean_y, s=22, color=col, edgecolor="black", lw=0.6, label=s)
    axes[0, 0].set(xlabel="Participant", ylabel="Blobs per image", title="(a) Number of blobs per image")
    axes[0, 1].set(xlabel="Participant", ylabel="Radius (px)", title="(b) Mean (dot) and largest (triangle) radius")
    axes[1, 0].set(xlabel="Blob radius (px)", ylabel="Share of blobs", title="(c) Blob radius, all blobs")
    axes[1, 1].set(xlim=(0, W), ylim=(H, 0), xlabel="x (px)", ylabel="y (px)",
                   title="(d) Mean centre per image (all blobs faint)")
    axes[1, 1].set_aspect("equal")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, 0.97), frameon=False)
    save(fig, "blob_dataset.png")

    # --- blob parameter effects (crops of hm20 participant 5)
    TOP, BOT = (0, 0, 640, 260), (20, 280, 660, 540)
    panels = [("(a) Default", {}, BOT), ("(b) threshold 0.02 (title crop)", dict(threshold=0.02), TOP),
              ("(c) max_sigma 6", dict(max_sigma=6), BOT),
              ("(d) max_sigma 20", dict(max_sigma=20), BOT),
              ("(e) num_sigma 2", dict(num_sigma=2), BOT), ("(f) overlap 1.0", dict(overlap=1.0), BOT)]
    fig, axes = plt.subplots(3, 2, figsize=(6.5, 3 * 3.2 * 260 / 640 + 0.6),
                             gridspec_kw=dict(hspace=0.22, wspace=0.03))
    for ax, (t, kw, crop) in zip(axes.flat, panels):
        b = detect_blobs(heat, **kw)
        show(ax, bgr, crop)
        draw_blobs(ax, b, numbers=False, cap=dict(BLOB, **kw)["max_sigma"], lw=1.4)
        ax.set_title(f"{t}: {len(b)} blobs")
    save(fig, "blob_params.png")

    # --- dataset-wide contour statistics
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.4), gridspec_kw=dict(hspace=0.75, wspace=0.28))
    for s in SLIDES:
        d = ne[ne.slide == s]; col = SLIDE_COLOURS[s]
        axes[0, 0].plot(d.participant, d.n_contours, "o", ms=4, color=col, label=s)
        axes[0, 1].plot(d.participant, d.coverage_pct, "o", ms=4, color=col, label=s)
        cc = conts_ne[conts_ne.slide == s]
        axes[1, 0].hist(cc.area, bins=np.logspace(np.log10(200), np.log10(1e5), 14), histtype="step",
                        lw=1.8, color=col, label=s, weights=np.full(len(cc), 1 / len(cc)))
        axes[1, 1].scatter(cc.area, cc.circularity, s=8, color=col, alpha=0.6, lw=0, label=s)
    axes[0, 0].set(xlabel="Participant", ylabel="Contours per image", title="(a) Number of contours per image")
    axes[0, 1].set(xlabel="Participant", ylabel="Area (% of slide)", title="(b) Total contour area per image")
    axes[1, 0].set(xscale="log", xlabel=r"Contour area (px$^2$)", ylabel="Share of contours",
                   title="(c) Contour area, all contours")
    axes[1, 1].set(xscale="log", xlabel=r"Contour area (px$^2$)", ylabel="Circularity",
                   title="(d) Circularity against area")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, 0.97), frameon=False)
    save(fig, "contour_dataset.png")

    # --- contour parameter effects
    fig = plt.figure(figsize=(6.5, 2.2))
    top = fig.add_gridspec(1, 2, wspace=0.32)
    tall = pd.DataFrame(stats["T_sweep_all"])
    ax = fig.add_subplot(top[0])
    ax.fill_between(tall["T"], tall.n - tall.sd, tall.n + tall.sd, color="0.85", lw=0)
    ax.plot(tall["T"], tall.n, "-", color="0.25", lw=2, label="Mean ± sd, 115 images")
    ax.plot(T_SWEEP, [ex[f"T_{T}_n"] for T in T_SWEEP], "-o", ms=3, color=SLIDE_COLOURS["hm20"],
            lw=1.5, label="hm20, participant 5")
    ax.axvline(CONT["T"], color="k", lw=0.8, ls=":")
    ax.set(xlabel="Threshold T", ylabel="Contours per image", title="(a) Number of contours", ylim=(0, 18))
    ax.legend(frameon=False, loc="upper right")
    ax = fig.add_subplot(top[1])
    ax.plot(tall["T"], tall.area / 1000, "-", color="0.25", lw=2, label="Mean, 115 images")
    ax.plot(T_SWEEP, [ex[f"T_{T}_area"] / 1000 for T in T_SWEEP], "-o", ms=3,
            color=SLIDE_COLOURS["hm20"], lw=1.5, label="hm20, participant 5")
    ax.axvline(CONT["T"], color="k", lw=0.8, ls=":")
    ax.set(xlabel="Threshold T", ylabel=r"Total area (1000 px$^2$)", title="(b) Total contour area", ylim=(0, 105))
    ax.legend(frameon=False, loc="upper right")
    raw_c, _ = detect_contours(heat_raw, blur=1, min_area=0)
    stats["raw_contours"] = dict(n=len(raw_c), title=int((contour_table(raw_c).cy < TITLE_Y).sum()))
    # each cleaning step on its own (example image)
    stats["single_cleaning_step"] = dict(
        opening_only=len(detect_contours(heat, blur=1, min_area=0)[0]),
        blur_only=len(detect_contours(heat_raw, blur=CONT["blur"], min_area=0)[0]),
        area_only=len(detect_contours(heat_raw, blur=1)[0]))
    save(fig, "contour_params.png")
    # threshold crops, 2 x 2 at full width, cropped to the bottom-left region where T changes the result
    TC, TT = (20, 330, 420, 540), (0, 0, 400, 210)
    crops = [("(a) T = 50", dict(T=50), TC), ("(b) T = 100 (default)", {}, TC),
             ("(c) T = 200", dict(T=200), TC), ("(d) No cleaning, title crop", None, TT)]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 2 * 3.2 * 210 / 400 + 0.55),
                             gridspec_kw=dict(wspace=0.04, hspace=0.2))
    for ax, (t, kw, crop) in zip(axes.flat, crops):
        show(ax, bgr, crop)
        c = raw_c if kw is None else detect_contours(heat, **kw)[0]
        draw_contours(ax, c, numbers=False, lw=2.6)
        ax.set_title(f"{t}: {len(c)} contours")
    save(fig, "contour_thresholds.png")

    # --- comparison
    hc = crop_box(preprocess(load(*EXAMPLES[2])), 20)
    CMP = (20, 225, 660, 540)          # bottom code lines plus the two weak green fixations
    asp = [(CMP[2] - CMP[0]) / (CMP[3] - CMP[1]), (hc[2] - hc[0]) / (hc[3] - hc[1])]
    fig = plt.figure(figsize=(6.5, 6.5 / sum(asp) + 1.95))
    outer = fig.add_gridspec(2, 1, height_ratios=[6.5 / sum(asp), 1.5], hspace=0.32)
    g1 = outer[0].subgridspec(1, 2, width_ratios=asp, wspace=0.03)
    for j, ((s, n), crop) in enumerate([(EXAMPLES[0], CMP), (EXAMPLES[2], hc)]):
        ax = fig.add_subplot(g1[j])
        im = load(s, n); h = preprocess(im)
        c, _ = detect_contours(h); b = detect_blobs(h)
        show(ax, im, crop)
        for cc in c:
            pts = np.vstack([cc[:, 0, :], cc[:1, 0, :]])
            ax.plot(pts[:, 0], pts[:, 1], color=PALETTE[0], lw=2.2,
                    path_effects=[pe.Stroke(linewidth=3.8, foreground="white"), pe.Normal()])
        for x, y, r, _ in b:
            ax.add_patch(plt.Circle((x, y), r, fill=False, lw=1.3, color="black", ls="--"))
        ax.set_title(f"({'ab'[j]}) {s}, participant {n}")
    g2 = outer[1].subgridspec(1, 2, wspace=0.3)
    ax = fig.add_subplot(g2[0])
    rng = np.random.default_rng(0)
    for s in SLIDES:
        d = ne[ne.slide == s]
        ax.scatter(d.n_contours + rng.uniform(-0.18, 0.18, len(d)), d.n_blobs, s=12, alpha=0.75,
                   color=SLIDE_COLOURS[s], lw=0, label=s)
    ax.plot([0, 13], [0, 13], "k:", lw=0.8)
    ax.set_xlim(0, 13)
    ax.set(xlabel="Contours per image", ylabel="Blobs per image",
           title=f"(c) Blobs against contours, r = {stats['compare']['corr_counts']:.2f}")
    ax.legend(frameon=False, loc="lower right", handletextpad=0.2, fontsize=7)
    ax = fig.add_subplot(g2[1])
    k = conts_ne.blobs_inside.clip(upper=6)
    cnt = k.value_counts().reindex(range(7), fill_value=0)
    stats["compare"]["blobs_inside_hist"] = cnt.astype(int).tolist()
    z = conts_ne[conts_ne.blobs_inside == 0]
    stats["compare"]["zero_blob_contours"] = dict(n=len(z), median_area=float(z.area.median()),
                                                  mean_circ=float(z.circularity.mean()),
                                                  median_area_all=float(conts_ne.area.median()))
    ax.bar(cnt.index, cnt.values, color=PALETTE[0], width=0.8)
    ax.set_xticks(range(7), ["0", "1", "2", "3", "4", "5", "6+"])
    ax.set(xlabel="Blob centres inside the contour", ylabel="Contours",
           title=f"(d) All {len(conts_ne)} contours")
    save(fig, "fig_compare.png")

    # cap rate on the real images for small max_sigma values (largest blob at the cap)
    with Pool() as pool:
        caps = pool.map(cap_rates, [f for f in files if (f[0], f[1]) in keys])
    stats["cap_rate"] = {ms: float(np.mean([c[ms] for c in caps])) for ms in (10, 20, 40)}

    # ============================================================ extra statistics for the discussion
    discs = {}
    for rad in (10, 20, 40):
        m = np.zeros((200, 200), np.uint8); cv2.circle(m, (100, 100), rad, 255, -1)
        c = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
        discs[rad] = 4 * np.pi * cv2.contourArea(c) / cv2.arcLength(c, True) ** 2
    stats["disc_circularity"] = discs
    stats["max_circularity"] = float(conts_ne.circularity.max())
    tcols = [f"T_{T}_n" for T in range(50, 201, 10)]
    rng_T = ne[tcols].max(axis=1) - ne[tcols].min(axis=1)
    stats["T_count_variation"] = dict(mean_range=float(rng_T.mean()), share_range_ge2=float((rng_T >= 2).mean()),
                                      share_change_50_200_ge2=float(((ne["T_50_n"] - ne["T_200_n"]).abs() >= 2).mean()))
    stats["compare"]["mean_blobs_inside"] = float(conts_ne.blobs_inside.mean())
    stats["grey"] = dict(mean_n=float(ne.grey_n.mean()), off_heat_share=float(ne.grey_off_heat.sum() / ne.grey_n.sum()))
    for o in OPEN_SWEEP:
        e = [d for d in stats["contour_sweep"]["open"] if d["value"] == o][0]
        e["circ"] = float(ne[f"open_{o}_circ"].mean())
    for m in AREA_SWEEP:
        e = [d for d in stats["contour_sweep"]["min_area"] if d["value"] == m][0]
        e.update(area=float(ne[f"minarea_{m}_area"].mean()), circ=float(ne[f"minarea_{m}_circ"].mean()))

    # --- when to use which: how well do LoG circles describe the irregular hm30 region?
    wu = {}
    for k in [("hm20", 5), ("hm30", 7)]:
        h = preprocess(load(*k)); b = detect_blobs(h); c, _ = detect_contours(h)
        bm, cm = blob_mask(b), contour_mask(c)
        wu["_".join(map(str, k))] = dict(n_blobs=len(b), n_contours=len(c), blob_area=int(bm.sum()),
                                         contour_area=int(cm.sum()), blob_outside_share=float((bm & ~cm).sum() / bm.sum()),
                                         contour_covered_by_blobs=float((bm & cm).sum() / cm.sum()))
    stats["when_to_use"] = wu

    # ============================================================ synthetic ground-truth test
    sd_all = pd.DataFrame(syn)

    def summarise(sd):
        n_fix = int(sd.n_fix.sum())
        def prf(tp, nd):
            pr, rc = tp / max(nd, 1), tp / n_fix
            return dict(precision=pr, recall=rc, f1=2 * pr * rc / max(pr + rc, 1e-9), n_det=nd / len(sd))
        out = dict(n_images=len(sd), n_fix=n_fix, fix_per_image=n_fix / len(sd), blob={}, contour={})
        for p, vals in BLOB_SWEEP.items():
            out["blob"][p] = []
            for v in vals:
                tp = sum(t for t, _ in sd[f"blob_{p}_{v}"]); nd = sum(n for _, n in sd[f"blob_{p}_{v}"])
                out["blob"][p].append(dict(value=v, iou=float(sd[f"iou_{p}_{v}"].mean()), **prf(tp, nd)))
        for T in T_SYNTH:
            fin = sum(a for a, _, _ in sd[f"T_{T}"]); nc = sum(b for _, b, _ in sd[f"T_{T}"])
            good = sum(c for _, _, c in sd[f"T_{T}"])
            out["contour"][T] = dict(recall=fin / n_fix, precision=good / max(nc, 1), n_det=nc / len(sd),
                                     fix_per_contour=fin / max(good, 1), iou=float(sd[f"iou_T_{T}"].mean()))
        w = np.concatenate(sd.weights.values)
        bh = np.concatenate(sd.blob_hit.values); ch = np.concatenate(sd.cont_hit.values)
        edges = [0, 0.4, 0.8, 1.6, np.inf]
        wb = np.digitize(w, edges[1:-1])
        out["by_weight"] = [dict(bin=f"{edges[k]}-{edges[k + 1]}", n=int((wb == k).sum()),
                                 blob=float(bh[wb == k].mean()), contour=float(ch[wb == k].mean()))
                            for k in range(4)]
        return out

    tune = summarise(sd_all[sd_all.seed < N_SYNTH // 2])
    sy = summarise(sd_all[(sd_all.seed >= N_SYNTH // 2) & (sd_all.seed < N_SYNTH)])      # held-out half
    an = summarise(sd_all[sd_all.seed >= N_SYNTH])
    best = lambda d, key: max(d, key=lambda e: e[key])["value"]
    sy["tuned_on_first_half"] = {p: dict(best_f1=best(tune["blob"][p], "f1"), best_iou=best(tune["blob"][p], "iou"))
                                 for p in BLOB_SWEEP}
    sy["aniso"] = dict(default=[e for e in an["blob"]["threshold"] if e["value"] == BLOB["threshold"]][0],
                       contour=an["contour"][CONT["T"]], n_images=an["n_images"], kernel=ANISO)
    stats["synthetic"] = sy

    fig = plt.figure(figsize=(6.5, 8.0))
    outer = fig.add_gridspec(2, 1, height_ratios=[3.66, 4.3], hspace=0.2)
    ax = fig.add_subplot(outer[0])
    fix = synth_scene(0); im = render(fix); h = preprocess(im)
    b = detect_blobs(h); _, hit = blob_hits(b, fix); c, _ = detect_contours(h)
    show(ax, im)
    for cc in c:
        pts = np.vstack([cc[:, 0, :], cc[:1, 0, :]])
        ax.plot(pts[:, 0], pts[:, 1], color=PALETTE[0], lw=1.6,
                path_effects=[pe.Stroke(linewidth=3, foreground="white"), pe.Normal()])
    d = np.hypot(b[:, None, 0] - fix[None, :, 0], b[:, None, 1] - fix[None, :, 1]) if len(b) else None
    from scipy.optimize import linear_sum_assignment
    rr, cc_ = linear_sum_assignment(np.where(d <= MATCH_TOL, d, 1e6))
    tp_b = set(rr[d[rr, cc_] <= MATCH_TOL])
    for k, (x, y, r, _) in enumerate(b):
        ax.add_patch(plt.Circle((x, y), r, fill=False, lw=1.4, color="black" if k in tp_b else "magenta",
                                ls="-" if k in tp_b else "--"))
    ax.plot(fix[hit, 0], fix[hit, 1], "P", ms=7, color="white", mec="black", mew=0.8, label="Fixation, found")
    ax.plot(fix[~hit, 0], fix[~hit, 1], "X", ms=7, color="cyan", mec="black", mew=0.8, label="Fixation, missed")
    ax.plot([], [], "-", color="black", label="LoG blob, hit"); ax.plot([], [], "--", color="magenta", label="LoG blob, false")
    ax.plot([], [], "-", color=PALETTE[0], lw=1.6, label="Contour")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=5, fontsize=7, frameon=False,
              handletextpad=0.3, columnspacing=1.0)
    ax.set_title(f"(a) Synthetic image: {len(fix)} fixations, {len(b)} blobs, {len(c)} contours")
    stats["synthetic"]["example"] = dict(n_fix=len(fix), n_blobs=len(b), hits=int(hit.sum()),
                                         false=int(len(b) - len(tp_b)), n_contours=len(c))
    g = outer[1].subgridspec(2, 2, wspace=0.3, hspace=0.62)
    ax = fig.add_subplot(g[0, 0])
    bt = pd.DataFrame(sy["blob"]["threshold"])
    for key, ls in [("precision", "-o"), ("recall", "-s"), ("f1", "-^")]:
        ax.plot(bt.value, bt[key], ls, ms=3.5, label=key.capitalize() if key != "f1" else "F1")
    ax.set(xscale="log", xlabel="LoG threshold", ylim=(0, 1.02), title="(b) LoG: threshold")
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5], ["0.02", "0.05", "0.1", "0.2", "0.5"])
    ax.minorticks_off()
    ax.axvline(BLOB["threshold"], color="k", lw=0.8, ls=":")
    ax.legend(frameon=False, loc="lower left")
    ax = fig.add_subplot(g[0, 1])
    bm = pd.DataFrame(sy["blob"]["max_sigma"])
    ax.plot(bm.value, bm.f1, "-^", ms=3.5, color="C2", label="Fixation F1")
    ax.plot(bm.value, bm.iou, "-D", ms=3.5, color="C4", label="Region IoU")
    ax.axhline(sy["contour"][CONT["T"]]["iou"], color=PALETTE[0], lw=1, ls="--", label="Contour IoU")
    ax.axvline(BLOB["max_sigma"], color="k", lw=0.8, ls=":")
    ax.set(xlabel="LoG max_sigma", ylim=(0, 1.02), title="(c) LoG: max_sigma")
    ax.legend(frameon=False, loc="lower right")
    ax = fig.add_subplot(g[1, 0])
    ct = pd.DataFrame(sy["contour"]).T
    ax.plot(ct.index, ct.precision, "-o", ms=3.5, label="Precision")
    ax.plot(ct.index, ct.recall, "-s", ms=3.5, label="Recall")
    ax.plot(ct.index, ct.iou, "-D", ms=3.5, color="C4", label="Region IoU")
    ax.axvline(CONT["T"], color="k", lw=0.8, ls=":")
    ax.set(xlabel="Contour threshold T", ylim=(0, 1.02), title="(d) Contours: threshold")
    ax.legend(frameon=False, loc="lower center", fontsize=7)
    ax = fig.add_subplot(g[1, 1])
    bw = pd.DataFrame(sy["by_weight"]); xk = np.arange(len(bw))
    ax.bar(xk - 0.2, bw.blob, 0.4, color="0.25", label="LoG")
    ax.bar(xk + 0.2, bw.contour, 0.4, color=PALETTE[0], label="Contour")
    ax.set_xticks(xk, ["< 0.4", "0.4–0.8", "0.8–1.6", "> 1.6"])
    ax.set(xlabel="Fixation weight (duration)", ylabel="Recall", ylim=(0, 1.3), title="(e) Recall by weight")
    ax.set_yticks([0, 0.5, 1])
    ax.legend(frameon=False, loc="upper left", ncol=2, handletextpad=0.3, columnspacing=0.8)
    save(fig, "blob_synthetic.png")

    # ============================================================ appendix: per-image tables (one per slide)
    parts = ["% generated by code/5_blob_contour.py -- do not edit by hand\n"
             "\\section{Appendix: per-image statistics}\n"
             "Tables~\\ref{tab:app-hm20}--\\ref{tab:app-hm30} list the blob and contour statistics of every image "
             "(also in \\texttt{code/results\\_per\\_image.csv}). Radii, positions, areas and perimeters are in "
             "full-resolution pixels; cover is the total contour area as a share of the $960\\times540$ slide. "
             "Images without heat spots are marked --.\n\n"]
    blob_area = blobs.groupby(["slide", "participant"]).area.mean().to_dict()
    for sl in SLIDES:
        rows = []
        for _, q in df[df.slide == sl].sort_values("participant").iterrows():
            if q.max_heat < EMPTY_HEAT:
                rows.append(f"{q.participant} & \\multicolumn{{11}}{{c}}{{-- (no heat spots)}} \\\\")
                continue
            rows.append(" & ".join([str(q.participant), f"{q.n_blobs:d}", f"{q.mean_r:.1f}", f"{q.min_r:.1f}",
                                    f"{q.max_r:.1f}", f"{blob_area[(sl, q.participant)]:,.0f}",
                                    f"{q.mean_x:.0f}", f"{q.mean_y:.0f}", f"{q.n_contours:d}",
                                    f"{q.mean_area:,.0f}", f"{q.mean_perimeter:,.0f}", f"{q.coverage_pct:.1f}"])
                        + " \\\\")
        parts.append(APPENDIX_HEAD + "\n".join("        " + x for x in rows) + "\n        \\bottomrule\n"
                     "    \\end{tabular}\n"
                     f"    \\caption{{Per-image statistics for slide \\texttt{{{sl}}} (P: participant).}}\n"
                     f"    \\label{{tab:app-{sl}}}\n\\end{{table}}\n\n")
    sec_dir = CODE_DIR.parent / "sections"
    if sec_dir.is_dir():
        (sec_dir / "8_appendix.tex").write_text("".join(parts))
    else:
        print(f"Note: {sec_dir} not found, appendix table not written.")

    with open(CODE_DIR / "results_stats.json", "w") as f:
        json.dump(stats, f, indent=1, default=float)
    sm = {r["index"]: r for r in stats["summary"]}
    sy = stats["synthetic"]
    d = [e for e in sy["blob"]["threshold"] if e["value"] == BLOB["threshold"]][0]
    print(f"Images: {stats['n_images']}, non-empty: {stats['n_nonempty']}")
    for k in SLIDES + ["all"]:
        r = sm[k]
        print(f"{k:5s} blobs/image {r['blobs_mean']:.1f} +- {r['blobs_sd']:.1f}, mean r {r['r_mean']:.1f} px, "
              f"contours/image {r['cont_mean']:.1f}, coverage {r['cov_mean']:.1f} %, circularity {r['circ_mean']:.2f}")
    print(f"own_log vs blob_log: {100 * stats['own_log']['match']:.0f} % of blobs match")
    print(f"Largest blob at the cap: {stats['cap_rate']}")
    print(f"Blobs per contour (centres inside): {stats['compare']['mean_blobs_inside']:.2f}, "
          f"blobs outside all contours: {100 * stats['compare']['outside_share']:.0f} %")
    print(f"Synthetic held-out: LoG P {d['precision']:.2f} R {d['recall']:.2f} F1 {d['f1']:.2f} IoU {d['iou']:.2f}; "
          f"contours T=100 P {sy['contour'][CONT['T']]['precision']:.2f} R {sy['contour'][CONT['T']]['recall']:.2f} "
          f"IoU {sy['contour'][CONT['T']]['iou']:.2f}")
    print("All numbers: results_stats.json and results_*.csv")


if __name__ == "__main__":
    main()
