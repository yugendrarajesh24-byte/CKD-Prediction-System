import streamlit as st

from utils.file_loader import load_dataset

st.set_page_config(page_title="Upload Dataset", page_icon="📤", layout="wide")

st.title("📤 Upload Dataset")
st.markdown("Upload a CKD dataset in CSV, XLS, XLSX, or ARFF format.")

uploaded_file = st.file_uploader(
    "Choose a dataset file",
    type=["csv", "xls", "xlsx", "arff"],
    accept_multiple_files=False,
)

if uploaded_file is not None:
    try:
        df, file_name = load_dataset(uploaded_file)
        st.session_state.dataset = df
        st.session_state.original_dataset = df.copy()
        st.session_state.target_column = None
        st.success(f"Dataset uploaded successfully: {file_name}")

        st.subheader("Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Dataset Name", file_name)
        with col2:
            st.metric("Rows", df.shape[0])
        with col3:
            st.metric("Columns", df.shape[1])
        with col4:
            st.metric("Missing Values", int(df.isna().sum().sum()))

        st.subheader("Preview")
        st.dataframe(df.head(10))

        st.subheader("Columns")
        st.write(df.columns.tolist())

        st.subheader("Missing Values")
        st.dataframe(df.isna().sum().to_frame("missing_values"))

        st.subheader("Data Types")
        st.dataframe(df.dtypes.to_frame("dtype"))

        st.subheader("Statistical Summary")
        st.dataframe(df.describe(include="all"))
    except Exception as exc:
        st.error(str(exc))
