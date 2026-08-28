#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PMV prediction web app (Streamlit).
Research demonstration tool accompanying the manuscript:
  Machine learning prediction of prolonged mechanical ventilation in heart
  failure: retrospective development and external validation.
"""

import streamlit as st
import pmv_model

st.set_page_config(page_title="PMV Prediction Tool", page_icon="🫁", layout="centered")

st.title("Prolonged mechanical ventilation risk calculator")
st.caption(
    "Heart failure · mechanically ventilated · prediction at ICU hour 72 "
    "(landmark design). Research tool, not for clinical use without local validation."
)

with st.expander("How to use and what the model is"):
    st.markdown(
        """
        This tool reproduces the XGBoost model from the manuscript. It predicts
        the probability that a mechanically ventilated patient with heart failure
        will remain ventilated for at least 7 days (PMV), using 14 features
        summarised from the first 72 h of the ICU stay.

        Internal validation AUC: 0.712 (95% CI 0.680-0.744).
        External validation AUC: 0.662 (95% CI 0.616-0.707).
        Predicted probabilities were systematically too extreme in the external
        cohort and require local recalibration (Platt scaling) before use.

        Feature definitions follow the manuscript Methods; trajectory features
        are 72-h summaries (mean, slope, mean absolute successive difference).
        """
    )

st.subheader("Static features (first 24 h)")
c1, c2 = st.columns(2)
with c1:
    resp_rate = st.number_input(
        "Mean respiratory rate (breaths/min)", min_value=5.0, max_value=60.0,
        value=20.0, step=0.5)
with c2:
    stroke = st.selectbox("History of stroke", options=["No", "Yes"], index=0)

st.subheader("Trajectory features (0-72 h)")
t1, t2 = st.columns(2)
t3, t4 = st.columns(2)
t5, t6 = st.columns(2)
t7, t8 = st.columns(2)

with t1:
    fio2_masd = st.number_input("FiO2 mean absolute successive difference (%)",
                                min_value=0.0, max_value=60.0, value=3.0, step=0.5)
with t2:
    fio2_slope = st.number_input("FiO2 slope (%/h)", min_value=-10.0, max_value=10.0,
                                 value=0.0, step=0.1)
with t3:
    fluid_slope = st.number_input("Fluid balance slope (mL/h)",
                                  min_value=-500.0, max_value=500.0, value=20.0, step=5.0)
with t4:
    glucose = st.number_input("Glucose mean (mg/dL)", min_value=40.0, max_value=500.0,
                              value=140.0, step=1.0)
with t5:
    peep_delta = st.number_input("PEEP delta (cmH2O)", min_value=0.0, max_value=30.0,
                                 value=5.0, step=0.5)
    peep_max = st.number_input("PEEP maximum (cmH2O)", min_value=0.0, max_value=40.0,
                               value=10.0, step=0.5)
with t6:
    peep_min = st.number_input("PEEP minimum (cmH2O)", min_value=0.0, max_value=30.0,
                               value=5.0, step=0.5)
    peep_slope = st.number_input("PEEP slope (cmH2O/h)", min_value=-5.0, max_value=5.0,
                                 value=0.0, step=0.05)
with t7:
    spo2_slope = st.number_input("SpO2 slope (%/h)", min_value=-10.0, max_value=10.0,
                                 value=0.0, step=0.1)
    vaso = st.number_input("Vasoactive drug exposure, first 3 days (days)",
                           min_value=0.0, max_value=3.0, value=0.0, step=0.5)
with t8:
    vr_max = st.number_input("Ventilator respiratory rate maximum (breaths/min)",
                             min_value=10.0, max_value=80.0, value=28.0, step=1.0)
    vr_mean = st.number_input("Ventilator respiratory rate mean (breaths/min)",
                              min_value=5.0, max_value=60.0, value=18.0, step=1.0)

values = {
    "resp_rate_mean": resp_rate,
    "stroke": 1 if stroke == "Yes" else 0,
    "traj_fio2_masd": fio2_masd,
    "traj_fio2_slope": fio2_slope,
    "traj_fluid_balance_slope_ml_h": fluid_slope,
    "traj_glucose_mg_dl_mean": glucose,
    "traj_peep_delta": peep_delta,
    "traj_peep_max": peep_max,
    "traj_peep_min": peep_min,
    "traj_peep_slope": peep_slope,
    "traj_spo2_slope": spo2_slope,
    "traj_vaso_dtr_days3": vaso,
    "traj_vent_resp_rate_max": vr_max,
    "traj_vent_resp_rate_mean": vr_mean,
}

if st.button("Calculate PMV risk", type="primary"):
    prob = pmv_model.predict(values)
    label = pmv_model.risk_label(prob)
    pct = prob * 100
    st.markdown("---")
    colA, colB = st.columns([1, 2])
    with colA:
        st.metric("Predicted probability of PMV", f"{pct:.1f}%")
    with colB:
        st.markdown(f"**Risk category: {label}**")
        st.progress(min(prob, 1.0))
        st.caption(
            "Suggested threshold 46% (Youden-optimal in internal validation). "
            "Probabilities should be recalibrated locally before clinical use."
        )

st.markdown("---")
st.caption(
    "Research demonstration only. This tool does not provide medical advice and "
    "has not been evaluated prospectively in clinical workflows."
)
