# ============================================================
# FRAUDLENS - ADVANCED DATA DRIFT MONITORING
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime, timezone
from scipy.stats import ks_2samp


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

REFERENCE_PATH = BASE_DIR / "data" / "processed" / "X_train.csv"
CURRENT_PATH = BASE_DIR / "data" / "processed" / "X_test.csv"

RESULT_PATH = BASE_DIR / "results" / "monitoring"
RESULT_PATH.mkdir(parents=True, exist_ok=True)

REPORT_PATH = RESULT_PATH / "drift_report.csv"
SUMMARY_PATH = RESULT_PATH / "drift_summary.csv"
HISTORY_PATH = RESULT_PATH / "monitoring_history.csv"

CHART_PATH = RESULT_PATH / "drift_visualization.png"
HISTORY_CHART_PATH = RESULT_PATH / "monitoring_history.png"


# ============================================================
# 2. DRIFT CONFIGURATION
# ============================================================

PSI_STABLE = 0.10
PSI_WARNING = 0.25

KS_SIGNIFICANCE_LEVEL = 0.05

BINS = 10
EPSILON = 1e-6


# ============================================================
# 3. LOAD DATASETS
# ============================================================

print("\n" + "=" * 60)
print("FRAUDLENS - ADVANCED DATA DRIFT MONITORING")
print("=" * 60)

print("\nLoading reference dataset...")

reference_data = pd.read_csv(REFERENCE_PATH)

print("Reference shape:", reference_data.shape)

print("\nLoading current dataset...")

current_data = pd.read_csv(CURRENT_PATH)

print("Current shape:", current_data.shape)


# ============================================================
# 4. DATA VALIDATION
# ============================================================

print("\nValidating datasets...")

if reference_data.empty or current_data.empty:
    raise ValueError("Reference or current dataset is empty!")

if list(reference_data.columns) != list(current_data.columns):
    raise ValueError("Feature columns do not match!")

if reference_data.isnull().any().any():
    raise ValueError("Reference dataset contains missing values!")

if current_data.isnull().any().any():
    raise ValueError("Current dataset contains missing values!")

if not all(
    pd.api.types.is_numeric_dtype(dtype)
    for dtype in reference_data.dtypes
):
    raise ValueError("All reference features must be numeric!")

if not np.isfinite(reference_data.to_numpy(dtype=float)).all():
    raise ValueError("Reference dataset contains infinite values!")

if not np.isfinite(current_data.to_numpy(dtype=float)).all():
    raise ValueError("Current dataset contains infinite values!")

print("Dataset validation successful!")


# ============================================================
# 5. POPULATION STABILITY INDEX
# ============================================================

def calculate_psi(reference, current, bins=10):

    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    edges = np.unique(
        np.quantile(
            reference,
            np.linspace(0, 1, bins + 1)
        )
    )

    # Handle constant reference features
    if len(edges) < 2:

        value = reference[0]

        delta = max(abs(value) * 1e-6, 1e-6)

        edges = np.array([
            -np.inf,
            value - delta,
            value + delta,
            np.inf
        ])

    else:

        edges[0] = -np.inf
        edges[-1] = np.inf

    reference_counts, _ = np.histogram(
        reference,
        bins=edges
    )

    current_counts, _ = np.histogram(
        current,
        bins=edges
    )

    reference_pct = reference_counts / len(reference)
    current_pct = current_counts / len(current)

    reference_pct = np.clip(
        reference_pct,
        EPSILON,
        None
    )

    current_pct = np.clip(
        current_pct,
        EPSILON,
        None
    )

    psi = np.sum(
        (current_pct - reference_pct)
        * np.log(current_pct / reference_pct)
    )

    return float(psi)


# ============================================================
# 6. DRIFT STATUS CLASSIFICATION
# ============================================================

def classify_drift(psi):

    if psi < PSI_STABLE:

        return "Stable"

    elif psi < PSI_WARNING:

        return "Warning"

    else:

        return "Critical"


# ============================================================
# 7. FEATURE-LEVEL DRIFT ANALYSIS
# ============================================================

print("\nCalculating feature-level drift...")

results = []

for feature in reference_data.columns:

    reference_values = reference_data[feature].to_numpy(
        dtype=float
    )

    current_values = current_data[feature].to_numpy(
        dtype=float
    )

    # PSI calculation
    psi_value = calculate_psi(
        reference_values,
        current_values,
        bins=BINS
    )

    # Kolmogorov-Smirnov statistical test
    ks_result = ks_2samp(
        reference_values,
        current_values
    )

    ks_statistic = float(ks_result.statistic)

    ks_pvalue = float(ks_result.pvalue)

    statistical_drift = (
        ks_pvalue < KS_SIGNIFICANCE_LEVEL
    )

    drift_status = classify_drift(psi_value)

    results.append({

        "Feature": feature,

        "PSI": psi_value,

        "Drift_Status": drift_status,

        "KS_Statistic": ks_statistic,

        "KS_P_Value": ks_pvalue,

        "Statistical_Drift": statistical_drift

    })


# ============================================================
# 8. GENERATE FEATURE DRIFT REPORT
# ============================================================

drift_report = pd.DataFrame(results)

drift_report = drift_report.sort_values(
    by="PSI",
    ascending=False
)

drift_report.to_csv(
    REPORT_PATH,
    index=False
)

print("\nFeature drift report saved.")


# ============================================================
# 9. DRIFT SUMMARY
# ============================================================

total_features = len(drift_report)

stable_count = (
    drift_report["Drift_Status"] == "Stable"
).sum()

warning_count = (
    drift_report["Drift_Status"] == "Warning"
).sum()

critical_count = (
    drift_report["Drift_Status"] == "Critical"
).sum()

statistical_count = (
    drift_report["Statistical_Drift"]
).sum()

maximum_psi = drift_report["PSI"].max()

average_psi = drift_report["PSI"].mean()

minimum_psi = drift_report["PSI"].min()

summary = pd.DataFrame([{

    "Timestamp": datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    ),

    "Reference_Rows": len(reference_data),

    "Current_Rows": len(current_data),

    "Total_Features": total_features,

    "Stable_Features": int(stable_count),

    "Warning_Features": int(warning_count),

    "Critical_Features": int(critical_count),

    "Statistically_Drifted_Features": int(statistical_count),

    "Maximum_PSI": maximum_psi,

    "Average_PSI": average_psi,

    "Minimum_PSI": minimum_psi

}])

summary.to_csv(
    SUMMARY_PATH,
    index=False
)


# ============================================================
# 10. MONITORING HISTORY
# ============================================================

print("\nUpdating monitoring history...")

if HISTORY_PATH.exists():

    history = pd.read_csv(HISTORY_PATH)

    history = pd.concat(
        [history, summary],
        ignore_index=True
    )

else:

    history = summary.copy()

history.to_csv(
    HISTORY_PATH,
    index=False
)


# ============================================================
# 11. FEATURE DRIFT VISUALIZATION
# ============================================================

print("\nGenerating feature drift visualization...")

plt.figure(figsize=(15, 7))

plt.bar(
    drift_report["Feature"],
    drift_report["PSI"]
)

plt.axhline(
    y=PSI_STABLE,
    linestyle="--",
    label="Warning threshold (0.10)"
)

plt.axhline(
    y=PSI_WARNING,
    linestyle="--",
    label="Critical threshold (0.25)"
)

plt.title(
    "FraudLens - Feature Data Drift Analysis",
    fontsize=16
)

plt.xlabel("Features")

plt.ylabel("Population Stability Index (PSI)")

plt.xticks(rotation=90)

plt.legend()

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    CHART_PATH,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 12. MONITORING HISTORY VISUALIZATION
# ============================================================

print("\nGenerating monitoring history chart...")

history["Timestamp"] = pd.to_datetime(
    history["Timestamp"],
    utc=True
)

plt.figure(figsize=(12, 6))

plt.plot(
    history["Timestamp"],
    history["Maximum_PSI"],
    marker="o",
    label="Maximum PSI"
)

plt.axhline(
    y=PSI_STABLE,
    linestyle="--",
    label="Warning threshold"
)

plt.axhline(
    y=PSI_WARNING,
    linestyle="--",
    label="Critical threshold"
)

plt.title(
    "FraudLens - Monitoring History",
    fontsize=16
)

plt.xlabel("Monitoring Time")

plt.ylabel("Maximum PSI")

plt.legend()

plt.grid(alpha=0.3)

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    HISTORY_CHART_PATH,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 13. FINAL MONITORING REPORT
# ============================================================

print("\n" + "=" * 60)

print("FRAUDLENS - DRIFT MONITORING SUMMARY")

print("=" * 60)

print("Reference rows:", len(reference_data))

print("Current rows:", len(current_data))

print("Total features:", total_features)

print("\nDrift classification:")

print("Stable features:", stable_count)

print("Warning features:", warning_count)

print("Critical features:", critical_count)

print(
    "Statistically drifted features:",
    statistical_count
)

print("\nPSI statistics:")

print("Maximum PSI:", round(maximum_psi, 6))

print("Average PSI:", round(average_psi, 6))

print("Minimum PSI:", round(minimum_psi, 6))


# ============================================================
# 14. OUTPUT FILES
# ============================================================

print("\n" + "=" * 60)

print("MONITORING OUTPUTS")

print("=" * 60)

print("Feature report:", REPORT_PATH)

print("Drift summary:", SUMMARY_PATH)

print("Monitoring history:", HISTORY_PATH)

print("Drift chart:", CHART_PATH)

print("History chart:", HISTORY_CHART_PATH)

print("\nAll monitoring outputs saved successfully!")