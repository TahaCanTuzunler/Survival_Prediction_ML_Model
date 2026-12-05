"""Fresh-process verification of the saved pipelines.

Run in a NEW terminal / Python session after train.py:
    python verify.py

It reloads every saved .joblib file and predicts the 3 test rows stored in
models/verification_samples.csv. The predictions must match the ones recorded
at training time; any difference means the saved files are not the models
that were evaluated.
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn

from common import MODELS_DIR, clean_raw

with open(MODELS_DIR / "metadata.json", encoding="utf-8") as f:
    meta = json.load(f)

trained_with = meta["versions"]["scikit-learn"]
if sklearn.__version__ != trained_with:
    print(f"WARNING: trained with scikit-learn {trained_with}, running {sklearn.__version__}")

samples = pd.read_csv(MODELS_DIR / "verification_samples.csv")
X = clean_raw(samples[meta["feature_columns"]])

all_ok = True
for name, info in meta["models"].items():
    model = joblib.load(MODELS_DIR / info["file"])
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]

    exp_pred = samples[f"expected_pred__{info['slug']}"].to_numpy()
    exp_proba = samples[f"expected_proba__{info['slug']}"].to_numpy()

    ok = np.array_equal(pred, exp_pred) and np.allclose(proba, exp_proba, atol=1e-6)
    all_ok &= ok
    print(f"{'PASS' if ok else 'FAIL'}  {name:<18} predictions={pred.tolist()}  "
          f"death probability={np.round(proba, 4).tolist()}")

print("\nAll saved pipelines reproduce their training-time predictions."
      if all_ok else "\nVerification FAILED - see the rows marked FAIL above.")
sys.exit(0 if all_ok else 1)
