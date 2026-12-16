"""Reusable EDA visualization helpers for the Heart Disease project.

Project: Heart Disease Risk Factor Analysis and Prediction Using Data Science
Course: Data Science (M23BCA503) | V Semester CSE (AI) | MIT Mysore
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


NUMERICAL_UNITS: dict[str, str] = {
    "AGE": "Age (years)",
    "SYSBP": "Systolic BP (mmHg)",
    "DIABP": "Diastolic BP (mmHg)",
    "TOTCHOL": "Total Cholesterol (mg/dL)",
    "CIGPDAY": "Cigarettes / Day",
    "BMI": "Body Mass Index (kg/m²)",
    "HEARTRTE": "Heart Rate (bpm)",
    "GLUCOSE": "Casual Glucose (mg/dL)",
}


def _ensure_parent(output_path: Path | str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_histograms(
    df: pd.DataFrame,
    columns: Sequence[str],
    output_path: Path | str,
    bins: int = 30,
) -> Path:
    """Plot a 2x4 grid of histograms with KDE and mean/median markers."""
    out = _ensure_parent(output_path)
    sns.set_theme(style="whitegrid")

    n_cols = 4
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4.4 * n_rows))
    axes_flat = np.array(axes).ravel()

    for idx, col in enumerate(columns):
        ax = axes_flat[idx]
        series = df[col].dropna()
        sns.histplot(series, bins=bins, kde=True, color="#2563eb", alpha=0.65, ax=ax)
        mean_v = series.mean()
        med_v = series.median()
        ax.axvline(mean_v, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Mean: {mean_v:.1f}")
        ax.axvline(med_v, color="#059669", linestyle="-.", linewidth=1.4, label=f"Median: {med_v:.1f}")
        ax.set_title(f"{col} (n={len(series):,})", fontsize=11, fontweight="bold")
        ax.set_xlabel(NUMERICAL_UNITS.get(col, col), fontsize=9.5)
        ax.set_ylabel("Participant Count", fontsize=9.5)
        ax.legend(fontsize=8, frameon=True)

    for j in range(len(columns), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        "Baseline Risk Factor Distributions (Framingham Incident CHD Cohort, n = 4,240)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_boxplots(
    df: pd.DataFrame,
    columns: Sequence[str],
    target_col: str,
    output_path: Path | str,
) -> Path:
    """Plot boxplots of numerical risk factors grouped by INCIDENT_CHD."""
    out = _ensure_parent(output_path)
    sns.set_theme(style="whitegrid")

    plot_df = df.copy()
    plot_df["Outcome_Label"] = plot_df[target_col].map(
        {0: "No Recorded CHD (0)", 1: "Incident CHD (1)"}
    )

    n_cols = 4
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4.6 * n_rows))
    axes_flat = np.array(axes).ravel()

    palette = {"No Recorded CHD (0)": "#3b82f6", "Incident CHD (1)": "#ef4444"}

    for idx, col in enumerate(columns):
        ax = axes_flat[idx]
        sub = plot_df[[col, "Outcome_Label"]].dropna()
        sns.boxplot(
            data=sub,
            x="Outcome_Label",
            y=col,
            hue="Outcome_Label",
            palette=palette,
            legend=False,
            width=0.55,
            fliersize=2.5,
            ax=ax,
        )
        ax.set_title(f"{col} by Outcome", fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(NUMERICAL_UNITS.get(col, col), fontsize=9.5)
        ax.tick_params(axis="x", labelsize=8.5)

    for j in range(len(columns), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        "Boxplots of Baseline Risk Factors Stratified by Incident CHD Status",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_scatterplots(
    df: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    target_col: str,
    output_path: Path | str,
) -> Path:
    """Plot bivariate scatterplots colored by INCIDENT_CHD status."""
    out = _ensure_parent(output_path)
    sns.set_theme(style="whitegrid")

    plot_df = df.copy()
    plot_df["Outcome"] = plot_df[target_col].map(
        {0: "No Recorded CHD (0)", 1: "Incident CHD (1)"}
    )

    n_cols = 2
    n_rows = int(np.ceil(len(pairs) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 5.2 * n_rows))
    axes_flat = np.array(axes).ravel()

    palette = {"No Recorded CHD (0)": "#2563eb", "Incident CHD (1)": "#dc2626"}

    for idx, (x_col, y_col) in enumerate(pairs):
        ax = axes_flat[idx]
        sub = plot_df[[x_col, y_col, "Outcome"]].dropna()
        sns.scatterplot(
            data=sub,
            x=x_col,
            y=y_col,
            hue="Outcome",
            palette=palette,
            alpha=0.45,
            s=22,
            edgecolor=None,
            ax=ax,
        )
        r_val = sub[x_col].corr(sub[y_col])
        ax.set_title(f"{x_col} vs. {y_col} (r = {r_val:.3f})", fontsize=11, fontweight="bold")
        ax.set_xlabel(NUMERICAL_UNITS.get(x_col, x_col), fontsize=10)
        ax.set_ylabel(NUMERICAL_UNITS.get(y_col, y_col), fontsize=10)
        ax.legend(title="Outcome", fontsize=8.5, title_fontsize=9)

    for j in range(len(pairs), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        "Bivariate Clinical Relationships Stratified by Incident CHD",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_correlation_heatmap(
    df: pd.DataFrame,
    columns: Sequence[str],
    output_path: Path | str,
) -> Path:
    """Plot an annotated Pearson correlation heatmap."""
    out = _ensure_parent(output_path)
    sns.set_theme(style="white")

    corr_matrix = df[list(columns)].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-0.4,
        vmax=1.0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.82, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title(
        "Pearson Correlation Heatmap: Baseline Risk Factors & INCIDENT_CHD",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out
