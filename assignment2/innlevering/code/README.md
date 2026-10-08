# Code for IT3212 Assignment 2 (Group 50)

One script per task. Each script writes its figures to `../figures/`, which is where
`main.tex` reads them from, and every number used in the report is either printed by the
script or, for `5_blob_contour.py`, written to `results_stats.json` and the `results_*.csv` files
(the per-image appendix table is generated as `../sections/8_appendix.tex`).

| Script | Report section |
|---|---|
| `1_fourier.py` | Fourier Transform (DFT, low-pass, high-pass, compression) |
| `2_pca.py` | PCA (own implementation, reconstruction, explained variance, MSE) |
| `3_hog.py` | HOG features |
| `4_lbp.py` | Local Binary Patterns (own implementation) |
| `5_blob_contour.py` | Blob detection and contour detection |
| `common.py` | Shared data and figure paths |

## Setup

```bash
pip install -r requirements.txt
```

Unzip the datasets from Canvas into `../data/` (or set the environment variable `IT3212_DATA` to the folder that contains them):

```
data/
  heatmap-performance/hm1 ... hm55/Heat Map (0).png ... Heat Map (39).png
  seg_train/forest/..., seg_train/glacier/...      (Intel Image Classification, only used by 4_lbp.py)
```

The standard test images (`camera`, `astronaut`, `horse`, `brick`, ...) come with `scikit-image`.

## Run

```bash
cd code
python 1_fourier.py
python 2_pca.py
python 3_hog.py
python 4_lbp.py
python 5_blob_contour.py
```

Tested with Python 3.13 (Python 3.11 or newer is required by numpy 2.4 / pandas 3.0). Every script is
deterministic (fixed random seeds). Approximate run times on a laptop: `1_fourier.py` 30 s, `2_pca.py`
5–8 min and about 3.5 GB RAM (eigen-decomposition of the 14,400 × 14,400 covariance matrix), `3_hog.py`
1 min, `4_lbp.py` a few seconds, `5_blob_contour.py` about 10 min (uses all CPU cores).
