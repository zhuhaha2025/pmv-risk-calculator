#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PMV prediction model wrapper (pure Python, no Streamlit dependency).
Loads the R-exported XGBoost model and exposes a predict() function.
"""

import os

import numpy as np
import xgboost as xgb

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "best_model_primary.model")

FEATURES = [
    "resp_rate_mean",
    "stroke",
    "traj_fio2_masd",
    "traj_fio2_slope",
    "traj_fluid_balance_slope_ml_h",
    "traj_glucose_mg_dl_mean",
    "traj_peep_delta",
    "traj_peep_max",
    "traj_peep_min",
    "traj_peep_slope",
    "traj_spo2_slope",
    "traj_vaso_dtr_days3",
    "traj_vent_resp_rate_max",
    "traj_vent_resp_rate_mean",
]

_booster = None


def load_model():
    global _booster
    if _booster is None:
        _booster = xgb.Booster(model_file=MODEL_PATH)
    return _booster


def predict(values):
    """values: dict or sequence in FEATURES order; returns float probability."""
    if isinstance(values, dict):
        x = np.array([values[f] for f in FEATURES], dtype=float)
    else:
        x = np.asarray(values, dtype=float)
    bst = load_model()
    dmat = xgb.DMatrix(x.reshape(1, -1), feature_names=FEATURES)
    return float(bst.predict(dmat)[0])


def risk_label(prob, threshold=0.46):
    if prob >= threshold:
        return "High risk"
    if prob >= 0.20:
        return "Intermediate risk"
    return "Low risk"
