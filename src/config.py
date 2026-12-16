"""Project-wide paths and modelling assumptions."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / os.getenv("DATA_DIR", "data")
DB_PATH = DATA_DIR / "homecredit.duckdb"
FEATURES_PATH = DATA_DIR / "features.parquet"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
EXPORTS_DIR = ROOT / "exports"

SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5

# Scorecard scaling: 600 points at 50:1 good:bad odds, 20 points to double the odds
BASE_SCORE = 600
BASE_ODDS = 50
PDO = 20

# Loss assumptions for the cut-off strategy (stated in README)
LGD = float(os.getenv("LGD", 0.45))  # Basel foundation-IRB LGD for senior unsecured exposure
# EAD = AMT_CREDIT (full loan amount drawn at default; conservative)

TARGET = "TARGET"
ID = "SK_ID_CURR"

for d in (MODELS_DIR, REPORTS_DIR, EXPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Protected attributes: never used as model inputs (kept only for fairness monitoring).
# CODE_GENDER: found in the first LightGBM run, where it was the #2 SHAP driver.
# NAME_FAMILY_STATUS / CNT_CHILDREN: marital and familial status (protected under e.g. US ECOA); found in a
# later compliance review of the scorecard's feature list.
PROTECTED = ["CODE_GENDER", "NAME_FAMILY_STATUS", "CNT_CHILDREN"]

# Profit assumption for the profit-based cut-off (stated in README):
# a loan that is repaid earns a net margin of MARGIN x loan amount over its life (interest after funding
# and operating costs); a defaulted loan loses LGD x EAD. Break-even PD = MARGIN / (MARGIN + LGD).
MARGIN = float(os.getenv("MARGIN", 0.10))
MARGIN_SENSITIVITY = [0.05, 0.10, 0.15]
