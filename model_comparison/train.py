"""Train, tune and compare 5 classifiers for patient survival prediction.

Run it as a script (`python train.py`) or cell by cell in VS Code interactive mode.

What it does
1. Loads the raw CSV and splits it 70/30 (stratified).
2. Builds one pipeline per model: imputation + one-hot encoding (+ scaling) + model.
   Because preprocessing is part of the pipeline, it is re-fitted inside every CV fold.
3. Tunes each pipeline with GridSearchCV (5-fold CV on the training set only).
4. Chooses the best model by its cross-validation score. The test set plays no part in the choice.
5. Evaluates every tuned model once on the test set, for reporting.
6. Saves the fitted pipelines, metadata and 3 verification rows (checked by verify.py).
"""

# %% Imports
import json
import os
import platform
import warnings

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from common import (CATEGORICAL_COLS, CV_FOLDS, DATA_PATH, DROP_COLS, MODELS_DIR,
                    RANDOM_STATE, RESULTS_DIR, TARGET, TEST_SIZE, clean_raw, read_table,
                    slugify)

# Hide MLP "did not converge" and library deprecation messages, also in the parallel CV workers
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning,ignore::UserWarning"  # ConvergenceWarning is a UserWarning

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# %% Load the raw data
df = clean_raw(read_table(DATA_PATH)).drop(columns=DROP_COLS)

X = df.drop(columns=[TARGET])
y = df[TARGET].astype(int)

print("Rows, columns:", X.shape)
print("Class balance (1 = dead):")
print(y.value_counts(normalize=True).round(3))

# %% Train / test split (70 / 30, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print("Train:", X_train.shape, " Test:", X_test.shape)

# %% Preprocessing - part of every pipeline, so it is fitted inside each CV fold
numeric_cols = [c for c in X.columns if c not in CATEGORICAL_COLS]


def make_preprocessor(scale: bool) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:  # distance- and gradient-based models need scaled inputs; trees don't
        numeric_steps.append(("scale", StandardScaler()))

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), numeric_cols),
        ("cat", categorical, CATEGORICAL_COLS),
    ])


# %% Selection metric - a weighted score that favours catching deaths
WEIGHTS = {"Recall": 0.4, "F1": 0.3, "ROC-AUC": 0.2, "Precision": 0.1}


def combined_score(y_true, y_pred, y_proba) -> float:
    return (WEIGHTS["Recall"] * recall_score(y_true, y_pred, zero_division=0)
            + WEIGHTS["F1"] * f1_score(y_true, y_pred, zero_division=0)
            + WEIGHTS["ROC-AUC"] * roc_auc_score(y_true, y_proba)
            + WEIGHTS["Precision"] * precision_score(y_true, y_pred, zero_division=0))


def combined_scorer(estimator, X_, y_) -> float:
    return combined_score(y_, estimator.predict(X_), estimator.predict_proba(X_)[:, 1])


# %% Models and hyperparameter grids
MODEL_SPECS = {
    "KNN": {
        "estimator": KNeighborsClassifier(),
        "scale": True,
        "grid": {
            "n_neighbors": list(range(1, 31, 2)),
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"],
        },
    },
    "SVM": {
        "estimator": SVC(probability=True, random_state=RANDOM_STATE),
        "scale": True,
        "grid": [
            {"kernel": ["rbf"], "C": [0.1, 1, 10, 100], "gamma": ["scale", 0.001, 0.01, 0.1],
             "class_weight": [None, "balanced"]},
            {"kernel": ["linear"], "C": [0.1, 1, 10, 100], "class_weight": [None, "balanced"]},
        ],
    },
    "Random Forest": {
        "estimator": RandomForestClassifier(random_state=RANDOM_STATE),
        "scale": False,
        "grid": {
            "n_estimators": [100, 300],
            "max_depth": [None, 5, 10],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 3],
            "max_features": ["sqrt", "log2"],
            "class_weight": [None, "balanced"],
        },
    },
    "Gradient Boosting": {
        "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "scale": False,
        "try_balanced_weights": True,  # no class_weight option, so balanced sample weights are tried instead
        "grid": {
            "n_estimators": [100, 200],
            "learning_rate": [0.01, 0.1],
            "max_depth": [2, 3, 5],
            "subsample": [0.8, 1.0],
            "min_samples_leaf": [1, 5],
        },
    },
    "MLP": {
        "estimator": MLPClassifier(solver="adam", max_iter=1000, early_stopping=True,
                                   random_state=RANDOM_STATE),
        "scale": True,
        "grid": {
            "hidden_layer_sizes": [(50,), (100,), (50, 50), (100, 50)],
            "activation": ["relu", "tanh"],
            "alpha": [0.0001, 0.001, 0.01],
            "learning_rate_init": [0.001, 0.01],
        },
    },
}


def with_prefix(grid):
    """Add the 'model__' prefix that Pipeline parameters need."""
    if isinstance(grid, list):
        return [with_prefix(g) for g in grid]
    return {f"model__{k}": v for k, v in grid.items()}


# %% Tune every model with 5-fold CV on the training set
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
tuned = {}

for name, spec in MODEL_SPECS.items():
    pipe = Pipeline([("prep", make_preprocessor(spec["scale"])), ("model", spec["estimator"])])

    weight_options = {"none": None}
    if spec.get("try_balanced_weights"):
        weight_options["balanced"] = compute_sample_weight("balanced", y_train)

    best = None
    for weight_name, weights in weight_options.items():
        search = GridSearchCV(pipe, with_prefix(spec["grid"]), scoring=combined_scorer,
                              cv=cv, n_jobs=-1)
        fit_params = {} if weights is None else {"model__sample_weight": weights}
        search.fit(X_train, y_train, **fit_params)
        if best is None or search.best_score_ > best["search"].best_score_:
            best = {"search": search, "sample_weight": weight_name}

    search = best["search"]
    tuned[name] = {
        "pipeline": search.best_estimator_,
        "cv_score": search.best_score_,
        "cv_std": search.cv_results_["std_test_score"][search.best_index_],
        "params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
        "sample_weight": best["sample_weight"],
    }
    print(f"{name:<18} CV combined score = {search.best_score_:.4f}  params = {tuned[name]['params']}")

# %% Choose the best model by CV score (test set not used)
cv_table = (pd.DataFrame({name: {"CV Combined Score": t["cv_score"], "CV Std": t["cv_std"]}
                          for name, t in tuned.items()}).T
            .sort_values("CV Combined Score", ascending=False))
cv_table.to_csv(RESULTS_DIR / "cv_comparison.csv")

best_name = cv_table.index[0]
print(cv_table.round(4))
print(f"\nBest model (chosen by cross-validation): {best_name}")

# %% Final evaluation on the held-out test set (reporting only)
test_rows = {}
for name, t in tuned.items():
    model = t["pipeline"]
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    test_rows[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
        "Combined Score": combined_score(y_test, y_pred, y_proba),
    }

test_table = pd.DataFrame(test_rows).T.loc[cv_table.index]   # same order as the CV ranking
test_table.to_csv(RESULTS_DIR / "test_results.csv")
print(test_table.round(4))

# %% Figures: confusion matrices and ROC curves (saved to results/)
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, (name, t) in zip(axes.ravel(), tuned.items()):
    ConfusionMatrixDisplay.from_estimator(t["pipeline"], X_test, y_test,
                                          display_labels=["Alive (0)", "Dead (1)"],
                                          cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(f"{name}  (test recall = {test_rows[name]['Recall']:.3f})")
axes.ravel()[-1].axis("off")
fig.suptitle("Confusion matrices - tuned models, test set")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "confusion_matrices.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 7))
for name, t in tuned.items():
    RocCurveDisplay.from_estimator(t["pipeline"], X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="Random guess (AUC = 0.50)")
ax.set_title("ROC curves - tuned models, test set")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "roc_curves.png", dpi=150)
plt.close(fig)
print("Figures saved to", RESULTS_DIR)

# %% Save the fitted pipelines + metadata
meta_models = {}
for name, t in tuned.items():
    slug = slugify(name)
    file_name = f"{slug}_pipeline.joblib"
    joblib.dump(t["pipeline"], MODELS_DIR / file_name)
    meta_models[name] = {
        "file": file_name,
        "slug": slug,
        "cv_combined_score": round(float(t["cv_score"]), 4),
        "best_params": t["params"],
        "sample_weight": t["sample_weight"],
    }

metadata = {
    "target": f"{TARGET}: 1 = died, 0 = alive",
    "feature_columns": list(X.columns),
    "categorical_columns": CATEGORICAL_COLS,
    "selection": {
        "metric": "Combined Score = 0.4*Recall + 0.3*F1 + 0.2*ROC-AUC + 0.1*Precision",
        "chosen_by": f"{CV_FOLDS}-fold cross-validation on the training set",
        "best_model": best_name,
        "best_model_file": meta_models[best_name]["file"],
    },
    "models": meta_models,
    "versions": {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
    },
}
with open(MODELS_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4, ensure_ascii=False, default=str)

# %% Save 3 test rows + the predictions made now, so verify.py can check a fresh reload
samples = X_test.head(3).copy()
for name, t in tuned.items():
    slug = slugify(name)
    samples[f"expected_pred__{slug}"] = t["pipeline"].predict(X_test.head(3))
    samples[f"expected_proba__{slug}"] = t["pipeline"].predict_proba(X_test.head(3))[:, 1]
samples.to_csv(MODELS_DIR / "verification_samples.csv", index=False)

print("Saved pipelines, metadata.json and verification_samples.csv to", MODELS_DIR)
print("Next: run `python verify.py` in a new terminal to check the saved files.")
