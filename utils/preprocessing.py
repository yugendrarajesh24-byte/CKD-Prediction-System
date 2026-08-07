from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


def detect_target_column(df: pd.DataFrame) -> str:
    keyword_candidates = ["ckd", "target", "class", "label", "disease"]
    lower_columns = [col.lower() for col in df.columns]
    for keyword in keyword_candidates:
        for index, col in enumerate(lower_columns):
            if keyword in col:
                return df.columns[index]
    return df.columns[-1]


def preprocess_dataset(
    df: pd.DataFrame,
    target_column: str | None = None,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    if target_column is None:
        target_column = detect_target_column(df)

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")

    features_df = df.drop(columns=[target_column]).copy()
    target_series = df[target_column].copy()

    numeric_features = features_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [col for col in features_df.columns if col not in numeric_features]

    preprocessors = []
    if numeric_features:
        preprocessors.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )
    if categorical_features:
        preprocessors.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            )
        )

    if not preprocessors:
        raise ValueError("No usable feature columns found for preprocessing.")

    preprocessor = ColumnTransformer(transformers=preprocessors, remainder="drop")
    X = preprocessor.fit_transform(features_df)

    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(target_series.astype(str))

    test_size = 0.25 if len(df) >= 20 else 0.2
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y if len(np.unique(y)) > 1 else None,
    )

    feature_names = preprocessor.get_feature_names_out().tolist()
    metadata = {
        "target_column": target_column,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "feature_names": feature_names,
        "target_classes": target_encoder.classes_.tolist(),
        "preprocessor": preprocessor,
        "target_encoder": target_encoder,
        "raw_feature_columns": features_df.columns.tolist(),
    }

    return metadata, X_train, X_test, y_train, y_test, X, y
