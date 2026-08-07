import streamlit as st

st.set_page_config(page_title="Dataset Information", page_icon="🧾", layout="wide")

st.title("🧾 Dataset Information")

if st.session_state.dataset is None:
    st.warning("Please upload a dataset first.")
    st.stop()


df = st.session_state.dataset

st.subheader("Dataset Summary")
st.dataframe(df.head(10))

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Rows", df.shape[0])
with col2:
    st.metric("Columns", df.shape[1])
with col3:
    st.metric("Numeric Columns", int(df.select_dtypes(include=['number']).shape[1]))
with col4:
    st.metric("Categorical Columns", int(df.select_dtypes(exclude=['number']).shape[1]))

st.subheader("Missing Values")
st.bar_chart(df.isna().sum())

st.subheader("Column Names")
st.write(df.columns.tolist())

st.subheader("Data Types")
st.dataframe(df.dtypes.to_frame("dtype"))
