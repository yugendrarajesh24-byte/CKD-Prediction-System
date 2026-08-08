import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve, precision_recall_curve


def plot_class_distribution(series: pd.Series):
    counts = series.value_counts().reset_index()
    counts.columns = ["class", "count"]
    fig = px.bar(counts, x="class", y="count", color="class", title="Class Distribution")
    return fig


def plot_missing_values(df: pd.DataFrame):
    missing = df.isna().sum().reset_index()
    missing.columns = ["feature", "missing"]
    missing = missing[missing["missing"] > 0]
    if missing.empty:
        return px.bar(title="No missing values detected")
    fig = px.bar(missing, x="feature", y="missing", color="feature", title="Missing Values")
    return fig


def plot_correlation_heatmap(df: pd.DataFrame):
    numeric_df = df.select_dtypes(include=["number"])
    if numeric_df.empty:
        return go.Figure()
    corr = numeric_df.corr(numeric_only=True)
    fig = px.imshow(corr, title="Correlation Heatmap")
    return fig


def plot_feature_importance(model, feature_names):
    if hasattr(model, "feature_importances_"):
        importance = pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
        importance = importance.sort_values("importance", ascending=False).head(15)
        fig = px.bar(importance, x="feature", y="importance", title="Feature Importance")
        return fig
    return px.bar(title="Feature importance unavailable for this model")


def plot_confusion_matrix(cm, labels):
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            text=cm,
            texttemplate="%{text}",
            colorscale="Blues"
        )
    )

    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual"
    )

    return fig


def plot_roc_curve(y_true, probabilities):
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC Curve"))
    fig.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line=dict(dash="dash"))
    fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    return fig


def plot_precision_recall_curve(y_true, probabilities):
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name="Precision-Recall Curve"))
    fig.update_layout(title="Precision-Recall Curve", xaxis_title="Recall", yaxis_title="Precision")
    return fig


def plot_model_comparison(results):
    comparison_df = pd.DataFrame(
        [
            {
                "Model": item["model_name"],
                "Accuracy": item["metrics"]["accuracy"],
                "F1 Score": item["metrics"]["f1"],
                "ROC-AUC": item["metrics"]["roc_auc"],
            }
            for item in results
        ]
    )
    fig = px.bar(comparison_df, x="Model", y=["Accuracy", "F1 Score", "ROC-AUC"], barmode="group", title="Model Comparison")
    return fig


def plot_prediction_probability(probabilities):
    fig = px.histogram(probabilities, nbins=20, title="Prediction Probability Distribution")
    return fig
