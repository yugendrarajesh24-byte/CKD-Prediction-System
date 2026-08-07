import streamlit as st

st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")

st.title("📊 Dashboard")
st.markdown("Welcome to the Chronic Kidney Disease Prediction System dashboard.")

if st.session_state.dataset is not None:
    dataset = st.session_state.dataset
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Dataset", dataset.shape[0])
    with col2:
        st.metric("Columns", dataset.shape[1])
    with col3:
        st.metric("Missing Values", int(dataset.isna().sum().sum()))
    with col4:
        st.metric("Target Column", st.session_state.get("target_column", "Unknown"))
else:
    st.warning("Upload a dataset to begin analysis.")

st.markdown("### Model Summary")
if st.session_state.model_results:
    results = st.session_state.model_results
    best = max(results, key=lambda item: item["metrics"]["accuracy"])
    st.success(f"Best model: {best['model_name']} with accuracy {best['metrics']['accuracy']}")
else:
    st.info("Train models from the Model Training page to see a summary here.")
