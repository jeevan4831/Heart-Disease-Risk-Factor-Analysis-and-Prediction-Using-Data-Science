"""Reusable data loading, cohort selection, validation, and preparation utilities.

Project: Heart Disease Risk Factor Analysis and Prediction Using Data Science
Course: Data Science (M23BCA503) | V Semester CSE (AI) | MIT Mysore

Design Note (Leakage Prevention):
    Missing predictor values are intentionally preserved in `cleaned_dataset.csv`.
    Imputation statistics (medians/modes) must be learned strictly on the training
    split inside a Scikit-learn Pipeline in Task 6 rather than computed on the full
    dataset prior to splitting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASELINE_PREDICTORS: list[str] = [
    "AGE",
    "SEX",
    "SYSBP",
    "DIABP",
    "TOTCHOL",
    "CURSMOKE",
    "CIGPDAY",
    "BMI",
    "DIABETES",
    "BPMEDS",
    "HEARTRTE",
    "GLUCOSE",
    "educ",
]

NUMERICAL_FEATURES: list[str] = [
    "AGE",
    "SYSBP",
    "DIABP",
    "TOTCHOL",
    "CIGPDAY",
    "BMI",
    "HEARTRTE",
    "GLUCOSE",
]

BINARY_FEATURES: list[str] = [
    "SEX",
    "CURSMOKE",
    "DIABETES",
    "BPMEDS",
]

NOMINAL_CATEGORICAL_FEATURES: list[str] = [
    "educ",
]

ENGINEERED_FEATURES: list[str] = [
    "PULSE_PRESSURE",
    "MAP_ESTIMATE",
]

EXCLUDED_COLUMNS: list[str] = [
    "RANDID",
    "PERIOD",
    "TIME",
    "PREVCHD",
    "PREVAP",
    "PREVMI",
    "PREVSTRK",
    "PREVHYP",
    "HDLC",
    "LDLC",
    "TIMECHD",
    "CVD",
    "TIMECVD",
    "MI_FCHD",
    "TIMEMIFC",
    "HOSPMI",
    "TIMEMI",
    "ANGINA",
    "TIMEAP",
    "STROKE",
    "TIMESTRK",
    "DEATH",
    "TIMEDTH",
    "HYPERTEN",
    "TIMEHYP",
]

SOURCE_TARGET_COL: str = "ANYCHD"
CLEANED_TARGET_COL: str = "INCIDENT_CHD"


def load_raw_dataset(raw_path: Path | str) -> pd.DataFrame:
    """Load the raw Framingham dataset from CSV in read-only fashion.

    Args:
        raw_path: Path to `raw_dataset.csv`.

    Returns:
        Raw DataFrame loaded directly from disk.

    Raises:
        FileNotFoundError: If `raw_path` does not exist.
    """
    path = Path(raw_path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw dataset file not found: {path.resolve()}")
    return pd.read_csv(path)


def select_incident_chd_cohort(
    df_raw: pd.DataFrame,
    expected_rows: int | None = 4240,
) -> pd.DataFrame:
    """Filter raw longitudinal records to the CHD-free baseline cohort.

    Applies:
        - `PERIOD == 1` (baseline examination cycle)
        - `PREVCHD == 0` (participants free of prevalent CHD at baseline)

    Args:
        df_raw: Raw longitudinal Framingham DataFrame.
        expected_rows: Optional expected cohort row count to verify. Pass None to
            skip strict count assertion.

    Returns:
        Filtered baseline DataFrame copy.

    Raises:
        ValueError: If required columns are missing, `RANDID` is not unique, or
            cohort count differs from `expected_rows`.
    """
    required_cols = {"PERIOD", "PREVCHD", "RANDID", SOURCE_TARGET_COL}
    missing_req = required_cols - set(df_raw.columns)
    if missing_req:
        raise ValueError(f"Missing required columns in raw dataset: {sorted(missing_req)}")

    baseline_df = df_raw[df_raw["PERIOD"] == 1].copy()
    cohort_df = baseline_df[baseline_df["PREVCHD"] == 0].copy()

    if not cohort_df["RANDID"].is_unique:
        dup_count = int(cohort_df["RANDID"].duplicated().sum())
        raise ValueError(f"Expected unique RANDID in baseline cohort, found {dup_count} duplicates.")

    if expected_rows is not None and len(cohort_df) != expected_rows:
        raise ValueError(
            f"Cohort row count mismatch: expected {expected_rows}, observed {len(cohort_df)}."
        )

    return cohort_df


def summarize_missing_values(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Compute missing value counts and percentages for selected columns.

    Args:
        df: Input DataFrame.
        columns: Optional subset of columns to inspect. Defaults to all columns.

    Returns:
        DataFrame indexed by column name with `Missing_Count` and `Missing_Pct`.
    """
    target_df = df[columns] if columns is not None else df
    missing_count = target_df.isnull().sum()
    missing_pct = (missing_count / len(target_df) * 100).round(2)
    summary = pd.DataFrame(
        {
            "Dtype": target_df.dtypes.astype(str),
            "Non_Null_Count": target_df.notnull().sum(),
            "Missing_Count": missing_count,
            "Missing_Pct": missing_pct,
        }
    )
    return summary


def validate_baseline_cohort(
    cohort_df: pd.DataFrame,
    predictors: list[str] | None = None,
    target_col: str = SOURCE_TARGET_COL,
) -> dict[str, Any]:
    """Run comprehensive integrity and clinical sanity checks on the baseline cohort.

    Reports findings transparently without silently modifying any records.

    Args:
        cohort_df: Filtered baseline cohort DataFrame (still containing PERIOD, PREVCHD, RANDID).
        predictors: Predictor column names to validate. Defaults to `BASELINE_PREDICTORS`.
        target_col: Outcome column name (`ANYCHD` before renaming or `INCIDENT_CHD` after).

    Returns:
        Dictionary summarizing validation check outcomes.
    """
    cols = predictors if predictors is not None else BASELINE_PREDICTORS
    missing_cols = [c for c in cols + [target_col] if c not in cohort_df.columns]
    if missing_cols:
        raise ValueError(f"Columns missing from cohort DataFrame: {missing_cols}")

    feature_target_cols = cols + [target_col]
    non_negative_cols = ["AGE", "SYSBP", "DIABP", "TOTCHOL", "CIGPDAY", "BMI", "HEARTRTE", "GLUCOSE"]

    results: dict[str, Any] = {
        "row_count": int(len(cohort_df)),
        "duplicate_feature_target_rows": int(cohort_df[feature_target_cols].duplicated().sum()),
        "duplicate_randid_count": int(cohort_df["RANDID"].duplicated().sum()) if "RANDID" in cohort_df.columns else None,
        "all_period_1": bool((cohort_df["PERIOD"] == 1).all()) if "PERIOD" in cohort_df.columns else None,
        "all_prevchd_0": bool((cohort_df["PREVCHD"] == 0).all()) if "PREVCHD" in cohort_df.columns else None,
        "target_missing_count": int(cohort_df[target_col].isnull().sum()),
        "target_unique_values": sorted(cohort_df[target_col].dropna().unique().tolist()),
        "target_counts": cohort_df[target_col].value_counts().sort_index().to_dict(),
        "non_numeric_columns": [
            c for c in feature_target_cols if not pd.api.types.is_numeric_dtype(cohort_df[c])
        ],
        "categorical_unique_values": {
            c: sorted(cohort_df[c].dropna().unique().tolist())
            for c in ["SEX", "CURSMOKE", "DIABETES", "BPMEDS", "educ"]
            if c in cohort_df.columns
        },
        "negative_value_counts": {
            c: int((cohort_df[c] < 0).sum())
            for c in non_negative_cols
            if c in cohort_df.columns
        },
        "sysbp_le_diabp_count": int((cohort_df["SYSBP"] <= cohort_df["DIABP"]).sum()),
        "nonsmoker_with_cigs_count": int(
            ((cohort_df["CURSMOKE"] == 0) & (cohort_df["CIGPDAY"] > 0)).sum()
        ),
        "smoker_with_zero_cigs_count": int(
            ((cohort_df["CURSMOKE"] == 1) & (cohort_df["CIGPDAY"] == 0)).sum()
        ),
        "smoker_with_missing_cigs_count": int(
            ((cohort_df["CURSMOKE"] == 1) & (cohort_df["CIGPDAY"].isna())).sum()
        ),
    }
    return results


def prepare_cleaned_dataset(
    df_raw: pd.DataFrame,
    predictors: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the leakage-free baseline cleaned dataset from raw Framingham records.

    Selects `PERIOD == 1` and `PREVCHD == 0`, retains only the 13 baseline risk-factor
    predictors plus `ANYCHD` renamed to `INCIDENT_CHD`, preserves missing predictor
    values for pipeline-based imputation during ML training, and validates the cohort.

    Args:
        df_raw: Raw longitudinal Framingham DataFrame.
        predictors: Optional override for predictor column names.

    Returns:
        Tuple of `(cleaned_df, validation_report)`.
    """
    selected_predictors = list(predictors) if predictors is not None else list(BASELINE_PREDICTORS)
    cohort_df = select_incident_chd_cohort(df_raw, expected_rows=4240)
    validation_report = validate_baseline_cohort(
        cohort_df, predictors=selected_predictors, target_col=SOURCE_TARGET_COL
    )

    cleaned_df = cohort_df[selected_predictors + [SOURCE_TARGET_COL]].rename(
        columns={SOURCE_TARGET_COL: CLEANED_TARGET_COL}
    ).reset_index(drop=True)

    # Confirm no excluded/leakage columns remain
    leaked_cols = [c for c in EXCLUDED_COLUMNS if c in cleaned_df.columns]
    if leaked_cols:
        raise ValueError(f"Leakage/excluded columns unexpectedly present: {leaked_cols}")

    return cleaned_df, validation_report


def save_cleaned_dataset(df_cleaned: pd.DataFrame, output_path: Path | str) -> Path:
    """Save the prepared dataset to CSV without writing the pandas index.

    Args:
        df_cleaned: Cleaned cohort DataFrame.
        output_path: Destination CSV path (`01_Dataset/cleaned_dataset.csv`).

    Returns:
        Resolved Path to the saved CSV file.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_cleaned.to_csv(out, index=False)
    return out


def add_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-free baseline clinical features from existing baseline columns.

    Engineered features:
        - `PULSE_PRESSURE`: `SYSBP - DIABP` (arterial stiffness indicator)
        - `MAP_ESTIMATE`: `DIABP + (SYSBP - DIABP) / 3.0` (mean arterial pressure)

    Args:
        df: Baseline feature DataFrame containing `SYSBP` and `DIABP`.

    Returns:
        Copy of `df` with engineered baseline features added.
    """
    out = df.copy()
    if {"SYSBP", "DIABP"}.issubset(out.columns):
        out["PULSE_PRESSURE"] = out["SYSBP"] - out["DIABP"]
        out["MAP_ESTIMATE"] = out["DIABP"] + (out["SYSBP"] - out["DIABP"]) / 3.0
    return out


def build_sklearn_preprocessor(
    numerical_cols: list[str] | None = None,
    binary_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Construct a leakage-free Scikit-learn preprocessing ColumnTransformer.

    Imputation and scaling parameters are learned exclusively during `.fit()` on
    training data folds.

    Args:
        numerical_cols: Continuous/count feature names.
        binary_cols: Binary indicator feature names.
        categorical_cols: Multi-class categorical feature names to one-hot encode.
        scale_numeric: Whether to apply `StandardScaler` after median imputation.

    Returns:
        Configured `ColumnTransformer`.
    """
    num_cols = list(numerical_cols) if numerical_cols is not None else list(NUMERICAL_FEATURES)
    bin_cols = list(binary_cols) if binary_cols is not None else list(BINARY_FEATURES)
    cat_cols = list(categorical_cols) if categorical_cols is not None else list(NOMINAL_CATEGORICAL_FEATURES)

    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("num", Pipeline(steps=num_steps), num_cols))
    if bin_cols:
        transformers.append(
            ("bin", Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))]), bin_cols)
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    raw_csv = project_root / "01_Dataset" / "raw_dataset.csv"
    df_raw_loaded = load_raw_dataset(raw_csv)
    cleaned, report = prepare_cleaned_dataset(df_raw_loaded)
    pre = build_sklearn_preprocessor()
    print("Self-test passed:")
    print("  Cleaned shape:", cleaned.shape)
    print("  Columns:", cleaned.columns.tolist())
    print("  Target counts:", cleaned[CLEANED_TARGET_COL].value_counts().sort_index().to_dict())
    print("  Preprocessor transformers:", [t[0] for t in pre.transformers])
