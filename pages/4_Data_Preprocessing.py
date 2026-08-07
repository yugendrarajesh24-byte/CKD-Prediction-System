import streamlit as st

from utils.preprocessing import detect_target_column, preprocess_dataset

st.set_page_config(page_title="Data Preprocessing", page_icon="🧹", layout="wide")

st.title("🧹 Data Preprocessing")

if st.session_state.dataset is None:
    st.warning("Please upload a dataset first.")
    st.stop()

df = st.session_state.dataset

st.subheader("Preprocessing Setup")

with st.expander("Choose target column"):
    target_column = st.selectbox("Select the target column", df.columns.tolist(), index=0)
    st.session_state.target_column = target_column

st.info("The app will automatically handle missing values, encode categorical data, scale numerical features, and split the dataset into train and test sets.")

if st.button("Run Preprocessing"):
    try:
        metadata, X_train, X_test, y_train, y_test, X, y = preprocess_dataset(df, target_column=st.session_state.target_column)
        st.session_state.prepared_data = {
            "metadata": metadata,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "X": X,
            "y": y,
        }
        st.success("Preprocessing complete.")

        st.subheader("Preprocessing Summary")
        st.write("Target column:", metadata["target_column"])
        st.write("Numeric features:", metadata["numeric_features"])
        st.write("Categorical features:", metadata["categorical_features"])
        st.write("Feature names:", metadata["feature_names"])
        st.write("Target classes:", metadata["target_classes"])
        st.write("Training samples:", X_train.shape[0])
        st.write("Test samples:", X_test.shape[0])
    except Exception as exc:
        st.error(str(exc))
