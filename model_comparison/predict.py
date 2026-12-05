"""Predict death risk for new patients with a saved pipeline.

The input is a RAW .csv or .xlsx file with the same columns as the training data
(the target column is not needed). All preprocessing happens inside the saved pipeline.

Usage
    python predict.py --input new_patients.csv
    python predict.py --input new_patients.csv --model models/svm_pipeline.joblib --output out.csv

Without --model, the best model chosen by cross-validation is used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from common import MODELS_DIR, clean_raw, read_table


def predict(input_path: Path, model_path: Path | None, output_path: Path) -> pd.DataFrame:
    with open(MODELS_DIR / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)

    if model_path is None:
        model_path = MODELS_DIR / meta["selection"]["best_model_file"]

    df = clean_raw(read_table(input_path))
    missing = [c for c in meta["feature_columns"] if c not in df.columns]
    if missing:
        raise SystemExit(f"Input file is missing these columns: {missing}")

    model = joblib.load(model_path)
    X = df[meta["feature_columns"]]

    out = df.copy()
    out["predicted_death"] = model.predict(X)                        # 1 = dead, 0 = alive
    out["death_probability"] = model.predict_proba(X)[:, 1].round(4)
    out.to_csv(output_path, index=False)

    print(f"Model: {model_path.name}")
    print(out[["predicted_death", "death_probability"]].head(10))
    print(f"\n{len(out)} predictions saved to {output_path}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict death risk with a saved pipeline.")
    parser.add_argument("--input", type=Path, required=True, help="raw CSV of patients")
    parser.add_argument("--model", type=Path, default=None, help="path to a .joblib pipeline")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args()
    predict(args.input, args.model, args.output)
