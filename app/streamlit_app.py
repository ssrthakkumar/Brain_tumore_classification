"""Clinician web UI.  streamlit run app/streamlit_app.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st
import pandas as pd
from src.inference import Predictor, load_image, DISCLAIMER

st.set_page_config(page_title="Brain MRI Decision Support", layout="wide")
st.title("Brain Tumour MRI - Decision Support")
st.warning(DISCLAIMER)


@st.cache_resource
def get_predictor():
    return Predictor()


files = st.file_uploader("Upload axial brain MRI slice(s) (PNG / JPG / DICOM)",
                         type=["png", "jpg", "jpeg", "dcm"], accept_multiple_files=True)
for f in files or []:
    try:
        rgb = load_image(f.read(), f.name)
    except Exception as e:
        st.error(f"{f.name}: {e}"); continue
    r = get_predictor().predict(rgb)
    st.subheader(f.name)
    c1, c2, c3 = st.columns(3)
    c1.image(rgb, caption="Input", use_container_width=True)
    c2.image(r.pop("gradcam_overlay"), caption="Grad-CAM (model attention, not a tumour outline)",
             use_container_width=True)
    with c3:
        st.metric("Model suggestion", r["prediction"].upper(), f"{r['confidence']*100:.1f}% (calibrated)")
        if r["needs_manual_review"]:
            st.error("Low confidence - manual radiologist review required.")
        st.bar_chart(pd.Series(r["probabilities"]))
    st.caption("Heat-maps can be misleading; verify against the image. Final reading rests with the clinician.")
