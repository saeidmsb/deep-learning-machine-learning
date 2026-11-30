
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------
# 1. Project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

# ----------------------------------------
# 2. Load experiment results
# ----------------------------------------

experiments = {
    "A": ("exp1_model_A", "exp2_model_A"),
    "B": ("exp1_model_B", "exp2_model_B"),
    "C": ("exp1_model_C", "exp2_model_C")
}

records = []

for model, (exp1, exp2) in experiments.items():

    for n, experiment_name in [(50, exp1), (500, exp2)]:

        path = RESULTS / f"{experiment_name}_metrics.csv"

        if not path.exists():
            raise FileNotFoundError(
                f"Missing results file: {path}"
            )

        df = pd.read_csv(path)
        row = df.iloc[0]

        record = {
            "model": model,
            "train_samples": n
        }

        for metric in [
            "train_accuracy",
            "val_accuracy",
            "test_accuracy",
            "train_loss",
            "val_loss",
            "test_loss"
        ]:
            record[metric] = (
                float(row[metric])
                if metric in df.columns
                else np.nan
            )

        # Recover final training/validation loss
        # from history if missing in metrics.csv
        history_path = (
            RESULTS / f"{experiment_name}_history.csv"
        )

        if history_path.exists():
            history = pd.read_csv(history_path)

            for metric in ["train_loss", "val_loss"]:
                if np.isnan(record[metric]):
                    record[metric] = float(
                        history[metric].iloc[-1]
                    )

        records.append(record)

results = pd.DataFrame(records)

results.to_csv(
    RESULTS / "exp1_exp2_comparison.csv",
    index=False
)

print("\n--- COMPARISON DATA ---")
print(results.to_string(index=False))

# ----------------------------------------
# 3. Shared chart settings
# ----------------------------------------

models = ["A", "B", "C"]
x = np.arange(len(models))
width = 0.35

colors = {
    50: "#4C78A8",
    500: "#F58518"
}

def save_chart(filename):
    plt.tight_layout()
    plt.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()

# ----------------------------------------
# 4. Compare Accuracy
# ----------------------------------------

accuracy_metrics = [
    ("train_accuracy", "Training Accuracy"),
    ("val_accuracy", "Validation Accuracy"),
    ("test_accuracy", "Test Accuracy")
]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (metric, title) in zip(axes, accuracy_metrics):

    for offset, n in [(-width / 2, 50), (width / 2, 500)]:

        subset = (
            results[results["train_samples"] == n]
            .set_index("model")
            .loc[models]
        )

        values = subset[metric].values * 100

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=f"n={n}",
            color=colors[n]
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1,
                f"{value:.1f}%",
                ha="center",
                fontsize=9
            )

    ax.set_title(title)
    ax.set_xticks(x, models)
    ax.set_xlabel("Model")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

fig.suptitle(
    "Accuracy Comparison: 50 vs 500 Training Samples",
    fontsize=15
)

save_chart("exp1_exp2_accuracy_comparison.png")

# ----------------------------------------
# 5. Compare Cross-Entropy Loss
# ----------------------------------------

loss_metrics = [
    ("train_loss", "Training CE Loss"),
    ("val_loss", "Validation CE Loss"),
    ("test_loss", "Test CE Loss")
]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (metric, title) in zip(axes, loss_metrics):

    for offset, n in [(-width / 2, 50), (width / 2, 500)]:

        subset = (
            results[results["train_samples"] == n]
            .set_index("model")
            .loc[models]
        )

        values = subset[metric].values

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=f"n={n}",
            color=colors[n]
        )

        for bar, value in zip(bars, values):
            if np.isfinite(value):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.02,
                    f"{value:.3f}",
                    ha="center",
                    fontsize=8
                )

    ax.set_title(title)
    ax.set_xticks(x, models)
    ax.set_xlabel("Model")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

fig.suptitle(
    "Cross-Entropy Loss Comparison: 50 vs 500 Samples",
    fontsize=15
)

save_chart("exp1_exp2_loss_comparison.png")

# ----------------------------------------
# 6. Compare Overfitting (Accuracy Gap)
# ----------------------------------------

results["accuracy_gap"] = (
    results["train_accuracy"]
    - results["val_accuracy"]
) * 100

fig, ax = plt.subplots(figsize=(9, 5))

for offset, n in [(-width / 2, 50), (width / 2, 500)]:

    subset = (
        results[results["train_samples"] == n]
        .set_index("model")
        .loc[models]
    )

    values = subset["accuracy_gap"].values

    bars = ax.bar(
        x + offset,
        values,
        width,
        label=f"n={n}",
        color=colors[n]
    )

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.5,
            f"{value:.1f}",
            ha="center",
            fontsize=10
        )

ax.set_title("Training vs Validation Accuracy Gap")
ax.set_xticks(x, models)
ax.set_xlabel("Model")
ax.set_ylabel("Accuracy Gap (percentage points)")
ax.legend()
ax.grid(axis="y", alpha=0.25)

save_chart("exp1_exp2_overfitting_comparison.png")

print("\nAll comparison charts saved successfully!")
