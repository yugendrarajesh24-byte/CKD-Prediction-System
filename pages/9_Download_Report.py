import streamlit as st
import pandas as pd
from io import BytesIO

from utils.report_generator import generate_evaluation_report

st.set_page_config(page_title="Download Report", page_icon="⬇️", layout="wide")

st.title("⬇️ Download Report")

if st.session_state.model_results:
    results = st.session_state.model_results
    if st.button("Generate PDF Report"):
        buffer = generate_evaluation_report(results, st.session_state.dataset.name if st.session_state.dataset is not None else "Uploaded Dataset", st.session_state.get("target_column", "target"))
        st.download_button("Download Evaluation Report PDF", data=buffer, file_name="ckd_evaluation_report.pdf", mime="application/pdf")

    if st.session_state.prediction_results is not None:
        csv_buffer = BytesIO()
        st.session_state.prediction_results.to_csv(csv_buffer, index=False)
        st.download_button("Download Prediction Results CSV", data=csv_buffer.getvalue(), file_name="prediction_results.csv", mime="text/csv")

    processed_data = st.session_state.dataset.copy() if st.session_state.dataset is not None else pd.DataFrame()
    processed_buffer = BytesIO()
    processed_data.to_csv(processed_buffer, index=False)
    st.download_button("Download Processed Dataset CSV", data=processed_buffer.getvalue(), file_name="processed_dataset.csv", mime="text/csv")
else:
    st.warning("Train models before generating reports.")
