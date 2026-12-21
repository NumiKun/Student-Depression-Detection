import pandas as pd, numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier

df = pd.read_csv(r"Dataset\Student_Depression_Dataset.csv")
y = (df.Depression == "Yes").astype(int)
for name, drop in [("full", ["Depression"]), ("no_health", ["Depression", "Health_condition"])]:
    X = df.drop(columns=drop)
    cats = X.select_dtypes("object").columns.tolist()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    m = CatBoostClassifier(iterations=300, verbose=0, random_seed=42, cat_features=cats)
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    print(name, roc_auc_score(yte, p), average_precision_score(yte, p))
