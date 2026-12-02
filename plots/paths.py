"""Paths shared by the analysis notebooks (run them with CWD = plots/)."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

ABSA_CORE = REPO_ROOT / "absa_core"
DATASETS = ABSA_CORE / "datasets"
RESULTS = REPO_ROOT / "results"
FINE_TUNINGS = REPO_ROOT / "_out_fine_tunings"
SYNTHETIC_EXAMPLES = REPO_ROOT / "_out_synthetic_examples"

TEMPLATES = REPO_ROOT / "plots" / "templates"
FONTS = REPO_ROOT / "plots" / "_fonts"
PAPER_OUTPUT = REPO_ROOT / "paper" / "output"
RAW_TABLES = RESULTS / "tables"

# External baselines, cloned next to this repository by default.
QAIE_DIR = Path(os.environ.get("QAIE_PATH", REPO_ROOT.parent / "QAIE-ABSA-2025-adaption"))
SELFGEN_DIR = Path(os.environ.get("SELFGEN_PATH", REPO_ROOT.parent / "SelfGen-ABSA"))

PAPER_OUTPUT.mkdir(parents=True, exist_ok=True)
RAW_TABLES.mkdir(parents=True, exist_ok=True)
