"""Reusable machine learning training and evaluation utilities.

Project: Heart Disease Risk Factor Analysis and Prediction Using Data Science
Course: Data Science (M23BCA503) | V Semester CSE (AI) | MIT Mysore

Design Principles:
    - Leakage prevention: Preprocessing (imputation, scaling, one-hot encoding)
      is encapsulated inside each Scikit-learn Pipeline and fitted strictly on
      training data.
    - Reproducibility: Fixed `random_state` across splits and classifiers.
    - Honest imbalance handling: `class_weight="balanced"` without synthetic data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from data_preprocessing import (
    BASELINE_PREDICTORS,
    CLEANED_TARGET_COL,
    EXCLUDED_COLUMNS,
    build_sklearn_preprocessor,
)


def load_cleaned_dataset(cleaned_path: Path | str) -> pd.DataFrame:
    """Load the prepared baseline cohort CSV (`cleaned_dataset.csv`)."""
    path = Path(cleaned_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {path.resolve()}")
    return pd.read_csv(path)


def split_features_target(
    df: pd.DataFrame,
    target_col: str = CLEANED_TARGET_COL,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictor matrix X and target vector y with leakage verification."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()

    leaked = set(EXCLUDED_COLUMNS + [target_col]).intersection(X.columns)
    if leaked:
        raise ValueError(f"Leakage/excluded columns detected in X: {sorted(leaked)}")

    missing_expected = set(BASELINE_PREDICTORS) - set(X.columns)
    if missing_expected:
        raise ValueError(f"Missing expected baseline predictors: {sorted(missing_expected)}")

    return X, y


def create_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a reproducible stratified train/test split over unique baseline participants."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_model_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Build leakage-free Scikit-learn pipelines for all three classifiers."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_sklearn_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", build_sklearn_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        class_weight="balanced",
                        max_depth=5,
                        min_samples_leaf=20,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_sklearn_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=8,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Compute Accuracy, Precision, Recall, F1-score, and ROC-AUC."""
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1_Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, y_prob)),
    }


def train_models_and_report(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = 42,
) -> tuple[dict[str, Pipeline], pd.DataFrame, pd.DataFrame]:
    """Fit all pipelines strictly on training data and compute train/CV/test metrics.

    Returns:
        Tuple of `(fitted_models, train_test_metrics_df, cv_summary_df)`.
    """
    pipelines = build_model_pipelines(random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    metric_rows: list[dict[str, Any]] = []
    cv_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}

    for model_name, pipe in pipelines.items():
        # Cross-validation strictly inside training set
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        cv_rows.append(
            {
                "Model": model_name,
                "CV_5Fold_AUC_Mean": float(cv_auc.mean()),
                "CV_5Fold_AUC_Std": float(cv_auc.std()),
            }
        )

        # Fit final model on full training split
        pipe.fit(X_train, y_train)
        fitted_models[model_name] = pipe

        for split_label, Xs, ys in [("Train", X_train, y_train), ("Test", X_test, y_test)]:
            y_pred = pipe.predict(Xs)
            y_prob = pipe.predict_proba(Xs)[:, 1]
            scores = compute_classification_metrics(ys, y_pred, y_prob)
            metric_rows.append(
                {
                    "Model": model_name,
                    "Split": split_label,
                    "Samples": int(len(ys)),
                    **scores,
                }
            )

    metrics_df = pd.DataFrame(metric_rows)
    cv_df = pd.DataFrame(cv_rows)
    return fitted_models, metrics_df, cv_df


def save_trained_models(
    fitted_models: dict[str, Pipeline],
    output_path: Path | str,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist fitted Scikit-learn pipelines and metadata with joblib."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "models": fitted_models,
        "metadata": metadata or {},
    }
    joblib.dump(bundle, out)
    return out


def load_trained_models(bundle_path: Path | str) -> dict[str, Any]:
    """Load persisted model bundle from joblib."""
    path = Path(bundle_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model bundle not found: {path.resolve()}")
    return joblib.load(path)


def get_confusion_matrix_dict(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, int]:
    """Return TN, FP, FN, TP counts for binary classification."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    df_clean = load_cleaned_dataset(project_root / "01_Dataset" / "cleaned_dataset.csv")
    X_all, y_all = split_features_target(df_clean)
    X_tr, X_te, y_tr, y_te = create_train_test_split(X_all, y_all, test_size=0.20, random_state=42)
    models_out, metrics_out, cv_out = train_models_and_report(X_tr, y_tr, X_te, y_te, random_state=42)
    print("Self-test passed. Trained models:", list(models_out.keys()))
    print("\n5-Fold Training CV ROC-AUC:")
    print(cv_out.round(4).to_string(index=False))
    print("\nTrain vs Test Metrics:")
    print(metrics_out.round(4).to_string(index=False))
