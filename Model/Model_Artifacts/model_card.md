# Model Card: Student Depression Risk Screening

## Purpose
Estimate the probability that a university student is experiencing depression using social, economic and academic information, and convert it into Low, Medium and High risk levels for screening prioritisation. This tool supports triage and is not a medical diagnosis.

## Algorithm
CatBoostClassifier with native categorical handling, Platt-scaled probabilities and a recall-targeted (at least 85% on out-of-fold data) screening threshold. Random seed: 42.

## Features
Numeric: Age, Current_semester, CGPA, Cost_without_study, Cost_per_Semester, Semester_Zero_Flag, Cost_Zero_Flag, Low_CGPA_Flag, Isolated_Bachelor
Categorical: Gender, Family_background, Relationship_status, Marital_status, Living_style, friend_circle, Home_division, Age_Group
Excluded on purpose: Health_condition (near-deterministic proxy of the target, see leakage audit in the notebook)

## Decision rules
Screening threshold (flag for follow-up): 0.2006
High-risk threshold: 0.2873

## Held-out test performance
ROC-AUC: 0.719
PR-AUC: 0.477
Recall at screening threshold: 0.833
Precision at screening threshold: 0.344
F2 at screening threshold: 0.649

## Files
catboost_depression_model.cbm, calibrator.joblib, model_config.json, inference.py, evaluation_metrics.json, cv_benchmark.csv, hyperparameter_search.csv, shap_global_importance.csv, shap_categorical_effects.csv, fairness_by_group.csv, gains_table.csv, oof_threshold_table.csv, test_predictions.csv, figures/

## Usage
Import predict_risk from inference.py and pass a DataFrame with the original dataset columns (without Depression and Health_condition).

## Limitations
Single-country observational survey data, self-reported attributes, moderate sample size, and no longitudinal information. Predictions should be validated locally and used only to prioritise human follow-up.
