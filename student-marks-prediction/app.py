"""Optional web interface: streamlit run app.py"""
import streamlit as st
from src.predict import DISCLAIMER, LIMITS, predict

st.title("Student Marks Prediction")
values = {n: st.text_input(f"{n.replace('_', ' ').title()} ({lo}-{hi})")
          for n, (lo, hi) in LIMITS.items()}
if st.button("Predict"):
    try:
        st.success(f"Predicted marks: {predict(values)}")
        st.info(DISCLAIMER)
    except ValueError as error:
        st.error(str(error))
