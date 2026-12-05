"""Shared settings and helpers used by train.py, verify.py and predict.py."""
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Settings - edit these to match your dataset
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent   # paths work from any working directory
DATA_PATH = BASE_DIR.parent / "Acute_Pancreatitis_Survival_Assignment_Student.xlsx"  # raw data (.xlsx or .csv)
SHEET_NAME = "PATIENT_DATA"               # used only for Excel files
TARGET = "SURVIVE"                        # outcome column: 1 = died, 0 = alive
CATEGORICAL_COLS = ["SEX", "ETIOLOGY"]    # text columns, one-hot encoded inside the pipeline
DROP_COLS = []                            # columns that must not be features, e.g. ["patient_id"]

RANDOM_STATE = 42
TEST_SIZE = 0.30
CV_FOLDS = 5

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"


def read_table(path: Path) -> pd.DataFrame:
    """Read a raw .xlsx (sheet SHEET_NAME) or .csv file."""
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=SHEET_NAME)
    return pd.read_csv(path)


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless text clean-up applied to raw data before it enters a pipeline.

    It learns nothing from the data (it only trims spaces and lower-cases SEX),
    so applying it before the train/test split causes no leakage. The same
    function is used at training and at prediction time, so inputs always match.
    """
    df = df.copy()
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.strip())
    if "SEX" in df.columns:
        df["SEX"] = df["SEX"].where(df["SEX"].isna(), df["SEX"].str.lower())
    return df


def slugify(name: str) -> str:
    """'Gradient Boosting' -> 'gradient_boosting'."""
    return name.lower().replace(" ", "_")
