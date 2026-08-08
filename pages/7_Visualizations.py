import streamlit as st

from utils.plots import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_missing_values,
    plot_model_comparison,
    plot_precision_recall_curve,
    plot_prediction_probability,
    plot_roc_curve,
)

st.set_page_config(page_title="Visualizations", page_icon="📈", layout="wide")

st.title("📈 Visualizations")

if st.session_state.dataset is None:
    st.warning("Please upload a dataset first.")
    st.stop()

df = st.session_state.dataset

if st.session_state.prepared_data is not None and st.session_state.model_results:
    result = st.session_state.model_results[0]
    st.plotly_chart(plot_class_distribution(df.iloc[:, -1]), use_container_width=True)
    st.plotly_chart(plot_missing_values(df), use_container_width=True)
    st.plotly_chart(plot_correlation_heatmap(df), use_container_width=True)
    st.plotly_chart(plot_feature_importance(result["model"], st.session_state.prepared_data["metadata"]["feature_names"]), use_container_width=True)
    st.plotly_chart(
    plot_confusion_matrix(result["metrics"]["confusion_matrix"]),
    width="stretch"
)
    if st.session_state.last_prediction is not None:
        st.plotly_chart(plot_prediction_probability([st.session_state.last_prediction["probability"]]), use_container_width=True)
else:
    st.info("Train a model to unlock the advanced visualization charts.")
