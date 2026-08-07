import streamlit as st

from utils.models import MODEL_DEFINITIONS, train_all_models, train_model

st.set_page_config(page_title="Model Training", page_icon="🤖", layout="wide")

st.title("🤖 Model Training")

if st.session_state.prepared_data is None:
    st.warning("Please run preprocessing before training models.")
    st.stop()

prepared = st.session_state.prepared_data
X_train = prepared["X_train"]
X_test = prepared["X_test"]
y_train = prepared["y_train"]
y_test = prepared["y_test"]

st.subheader("Training Options")
selected_models = st.multiselect("Select models to train", list(MODEL_DEFINITIONS.keys()), default=list(MODEL_DEFINITIONS.keys())[:3])

if st.button("Train Selected Models"):
    results = []
    for model_name in selected_models:
        with st.spinner(f"Training {model_name}..."):
            result = train_model(model_name, X_train, X_test, y_train, y_test)
            results.append(result)
    st.session_state.model_results = results
    st.session_state.selected_model_name = selected_models[0] if selected_models else None
    st.success("Training complete.")

    st.subheader("Model Comparison")
    comparison_data = []
    for item in results:
        metrics = item["metrics"]
        comparison_data.append({
            "Model": item["model_name"],
            "Accuracy": metrics["accuracy"],
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1 Score": metrics["f1"],
            "ROC-AUC": metrics["roc_auc"],
            "Training Time": item["training_time"],
            "Prediction Time": item["prediction_time"],
        })
    st.dataframe(comparison_data)

if st.session_state.model_results:
    st.subheader("Saved Results")
    st.dataframe(
        [
            {
                "Model": item["model_name"],
                "Accuracy": item["metrics"]["accuracy"],
                "Precision": item["metrics"]["precision"],
                "Recall": item["metrics"]["recall"],
                "F1 Score": item["metrics"]["f1"],
                "ROC-AUC": item["metrics"]["roc_auc"],
            }
            for item in st.session_state.model_results
        ]
    )
