import sys
import platform
import joblib
import sklearn
import streamlit as st

st.write(f"Python version: {sys.version}")
st.write(f"Platform: {platform.platform()}")
st.write(f"Joblib version: {joblib.__version__}")
st.write(f"Scikit-learn version: {sklearn.__version__}")
