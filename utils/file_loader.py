import io
import tempfile
from typing import Tuple

import pandas as pd
import streamlit as st
from scipy.io import arff

SUPPORTED_EXTENSIONS = ["csv", "xls", "xlsx", "arff"]


def load_dataset(uploaded_file) -> Tuple[pd.DataFrame, str]:
    if uploaded_file is None:
        raise ValueError("No file uploaded.")

    file_name = uploaded_file.name.lower()
    suffix = file_name.split(".")[-1]

    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix}")

    try:
        if suffix == "csv":
            df = pd.read_csv(uploaded_file)
        elif suffix in {"xls", "xlsx"}:
            df = pd.read_excel(uploaded_file)
        else:
            raw_text = uploaded_file.getvalue().decode("utf-8", errors="ignore")
            data = arff.loads(raw_text)
            df = pd.DataFrame(data)
        return df, file_name
    except Exception as exc:
        raise ValueError(f"Unable to read the uploaded file: {exc}") from exc


def get_dataset_preview(df: pd.DataFrame, rows: int = 10) -> pd.DataFrame:
    return df.head(rows)
