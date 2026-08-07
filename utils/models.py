import time
from typing import Dict, List

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from utils.evaluation import compute_metrics


MODEL_DEFINITIONS = {
    "Decision Tree (ID3 using entropy)": lambda: DecisionTreeClassifier(criterion="entropy", random_state=42),
    "Decision Tree (J48 equivalent)": lambda: DecisionTreeClassifier(criterion="entropy", max_depth=6, min_samples_leaf=2, random_state=42),
    "Naive Bayes": lambda: GaussianNB(),
    "K-Nearest Neighbors": lambda: KNeighborsClassifier(n_neighbors=5),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=120, random_state=42),
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000, random_state=42),
    "Support Vector Machine": lambda: SVC(probability=True, random_state=42),
}


def train_model(model_name: str, X_train, X_test, y_train, y_test):
    if model_name not in MODEL_DEFINITIONS:
        raise ValueError(f"Unknown model: {model_name}")

    start_time = time.perf_counter()
    model = MODEL_DEFINITIONS[model_name]()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time

    pred_start = time.perf_counter()
    y_pred = model.predict(X_test)
    prediction_time = time.perf_counter() - pred_start

    probabilities = model.predict_proba(X_test)[:, 1] if len(np.unique(y_test)) > 1 else np.zeros_like(y_pred, dtype=float)
    metrics = compute_metrics(y_test, y_pred, probabilities)

    return {
        "model_name": model_name,
        "model": model,
        "metrics": metrics,
        "training_time": round(training_time, 4),
        "prediction_time": round(prediction_time, 4),
        "y_pred": y_pred,
        "probabilities": probabilities,
    }


def train_all_models(X_train, X_test, y_train, y_test) -> List[Dict[str, object]]:
    results = []
    for model_name in MODEL_DEFINITIONS:
        results.append(train_model(model_name, X_train, X_test, y_train, y_test))
    return results
