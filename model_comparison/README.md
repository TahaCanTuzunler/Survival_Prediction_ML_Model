# Survival Prediction – Five-Model Comparison

Part 2 of this repository. Predicting whether a patient dies (1) or survives (0) with five classifiers: **KNN, SVM, Random Forest, Gradient Boosting and an MLP neural network**. The project's priority is catching deaths, so the models are compared on a score that weights Recall most heavily.

## Method

- **Split:** 70% train / 30% test, stratified on the outcome.
- **Preprocessing inside the pipeline:** median imputation for numeric columns, most-frequent imputation and one-hot encoding for `sex` and `ETIOLOGY`, and scaling for KNN, SVM and MLP. Because preprocessing is part of each pipeline, it is re-fitted inside every cross-validation fold, so no information leaks from validation or test data.
- **Tuning:** `GridSearchCV` with stratified 5-fold cross-validation on the training set. Class imbalance is handled with `class_weight="balanced"` (SVM, Random Forest) or balanced sample weights (Gradient Boosting) where that scores better.
- **Selection metric:**
  `Combined Score = 0.4 × Recall + 0.3 × F1 + 0.2 × ROC-AUC + 0.1 × Precision`
  Recall carries the most weight because a missed death is the costliest error. Accuracy is reported but not used, since it is misleading when deaths are rare.
- **Model choice:** the model with the best **cross-validation** score is selected. The test set is used only once, at the end, to report final performance.

## Results

Best model (chosen by cross-validation): **SVM** (RBF kernel, C = 0.1, balanced class weights).

The test set has 401 patients, 40 of whom died.

| Model | CV Combined Score | Test Recall | Test Precision | Test F1 | Test ROC-AUC | Test Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| **SVM** | **0.560** | **0.750** | 0.213 | 0.332 | **0.808** | 0.698 |
| Gradient Boosting | 0.503 | 0.575 | 0.247 | 0.346 | 0.775 | 0.783 |
| Random Forest | 0.497 | 0.500 | 0.308 | 0.381 | 0.763 | 0.838 |
| MLP | 0.274 | 0.000 | 0.000 | 0.000 | 0.684 | 0.895 |
| KNN | 0.244 | 0.300 | 0.364 | 0.329 | 0.621 | 0.878 |

SVM catches 30 of the 40 deaths in the test set, at the cost of more false alarms (precision 0.21). That trade fits the goal, since missing a death is the costliest error. MLP reaches the highest accuracy by predicting almost everyone as alive, which shows why accuracy was not used for selection.

![ROC curves](results/roc_curves.png)
![Confusion matrices](results/confusion_matrices.png)

## Folder structure

```
model_comparison/
├── common.py                  # shared settings (data path, target, columns) and clean-up helper
├── train.py                   # trains, tunes, compares and saves all models
├── verify.py                  # reloads the saved models in a fresh process and checks 3 predictions
├── predict.py                 # predicts death risk for new patients from a raw CSV
├── requirements.txt
├── models/
│   ├── *_pipeline.joblib      # fitted pipelines (preprocessing + model)
│   ├── metadata.json          # feature columns, best parameters, CV scores, library versions
│   └── verification_samples.csv
└── results/
    ├── cv_comparison.csv      # cross-validation scores (used for model selection)
    ├── test_results.csv       # final test-set metrics
    ├── confusion_matrices.png
    └── roc_curves.png
```

## How to run

```bash
cd model_comparison
pip install -r requirements.txt

# 1. Check the saved models in a fresh process (no dataset needed):
python verify.py

# 2. Predict for new patients (raw .csv or .xlsx with the same columns, no target needed):
python predict.py --input new_patients.csv
python predict.py --input new_patients.csv --model models/gradient_boosting_pipeline.joblib

# 3. Retrain from scratch (uses the dataset in the repository root):
python train.py
```

The saved pipelines accept **raw data**: text columns such as `SEX` ("Male"/"Female") and `ETIOLOGY` go in as they are, missing values are imputed, and all encoding happens inside the pipeline. The models were trained with Python 3.13 and the library versions in `requirements.txt`.

For SVM, `predict` uses the decision boundary, while `predict_proba` uses a separately calibrated probability, so the two can disagree for patients near the boundary.

## Data

1,334 acute pancreatitis cases from a course-prepared teaching version of the data in Ince et al., *Early prediction of the severe course, survival, and ICU requirements in acute pancreatitis by artificial intelligence*, Pancreatology (2023), [doi:10.1016/j.pan.2022.12.005](https://doi.org/10.1016/j.pan.2022.12.005). 16 admission features (demographics, history, lab values and etiology). Target `SURVIVE`: 1 = died within one month, 0 = alive. About 12% of the BUN, CRP and DIABETES values are missing.

The dataset file is in the repository root (`Acute_Pancreatitis_Survival_Assignment_Student.xlsx`, sheet `PATIENT_DATA`).

This is an educational project, not a clinical tool.
