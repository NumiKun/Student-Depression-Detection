import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

BASE_DIR = Path(__file__).resolve().parent
CONFIG = json.loads((BASE_DIR / "model_config.json").read_text())
MODEL = CatBoostClassifier()
MODEL.load_model(str(BASE_DIR / "catboost_depression_model.cbm"))
CALIBRATOR = joblib.load(BASE_DIR / "calibrator.joblib")


def add_features(frame):
    out = frame.copy()
    out["Semester_Zero_Flag"] = (out["Current_semester"] == 0).astype(int)
    out["Cost_Zero_Flag"] = (out["Cost_without_study"] == 0).astype(int)
    out["Low_CGPA_Flag"] = (out["CGPA"] < 3.0).astype(int)
    out["Isolated_Bachelor"] = ((out["friend_circle"] == "No") & (out["Living_style"] == "Bachelor")).astype(int)
    out["Cost_per_Semester"] = out["Cost_without_study"] / (out["Current_semester"] + 1)
    out["Age_Group"] = pd.cut(out["Age"], bins=[0, 20, 22, 24, 120], labels=["<=20", "21-22", "23-24", "25+"]).astype(str)
    return out


def to_logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def predict_risk(frame):
    prepared = add_features(frame)[CONFIG["model_features"]]
    raw = MODEL.predict_proba(prepared)[:, 1]
    probability = CALIBRATOR.predict_proba(to_logit(raw))[:, 1]
    low_cut = CONFIG["screening_threshold"]
    high_cut = CONFIG["high_risk_threshold"]
    level = np.where(probability >= high_cut, "High", np.where(probability >= low_cut, "Medium", "Low"))
    return pd.DataFrame({"risk_probability": probability, "risk_level": level, "flag_for_screening": probability >= low_cut}, index=frame.index)
