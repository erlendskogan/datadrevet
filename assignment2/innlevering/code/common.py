"""Shared paths and plot style for all scripts in this folder.

Datasets are read from DATA_DIR (default: ../data next to this folder, or the
environment variable IT3212_DATA). Expected layout:

    data/heatmap-performance/hm1 ... hm55/Heat Map (0..39).png   (Canvas)
    data/seg_train/forest, glacier, ...                          (Intel Image Classification, Canvas)

All figures are written to ../figures, which is where the report reads them from.
"""
import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("IT3212_DATA", CODE_DIR.parent / "data"))
HEATMAPS = DATA_DIR / "heatmap-performance"
INTEL = DATA_DIR / "seg_train"
FIG_DIR = CODE_DIR.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def heatmap_path(slide, participant):
    """Path to the heatmap of one participant (0-39) on one slide ('hm1'-'hm55')."""
    path = HEATMAPS / slide / f"Heat Map ({participant}).png"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Unzip heatmap-performance from Canvas into {DATA_DIR}/.")
    return path
