import argparse
import os
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Replace with your actual CSV file path
csv_file = 'outputs_no_patch/fold_5_metrics.csv'

def _prompt_with_default(prompt_text: str, default: str) -> str:
    """Prompt the user, falling back to *default* when they just hit <enter>."""
    response = input(f"{prompt_text} [{default}]: ").strip()
    return response or default


def _discover_metrics(df: pd.DataFrame):
    """Return a list of base metric names that have both Train and Val columns."""
    metrics = []
    for col in df.columns:
        if col.startswith("Train "):
            base = col[len("Train ") :]
            if f"Val {base}" in df.columns:
                metrics.append(base)
    return metrics


def _plot_single_metric(df: pd.DataFrame, metric: str, epochs, output_dir: Path, show: bool, title_suffix: str):
    """Create and save (and optionally show) a plot for *metric*."""
    train_col, val_col = f"Train {metric}", f"Val {metric}"

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, df[train_col], label="Train", marker="o")
    plt.plot(epochs, df[val_col], label="Validation", marker="x")
    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.title(f"Train vs Validation {metric}{title_suffix}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    filename = f"{metric.lower().replace(' ', '_')}.png"
    save_path = output_dir / filename
    plt.savefig(save_path)
    if show:
        plt.show()
    plt.close()
    print(f"Saved plot → {save_path}")


def generate_plots(csv_path: Path, output_dir: Path, show: bool = False):
    """Generate plots for every Train/Val metric pair contained in *csv_path*."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    epochs = df["Epoch"] if "Epoch" in df.columns else range(len(df))

    metrics = _discover_metrics(df)
    if not metrics:
        print("⚠️  No Train/Val metric pairs found in the CSV. Nothing to plot.")
        return

    title_suffix = f" ({csv_path.parent.name})" if csv_path.parent.name else ""

    for metric in metrics:
        _plot_single_metric(df, metric, epochs, output_dir, show, title_suffix)


def main():
    DEFAULT_CSV = Path("outputs_no_patch/fold_1_metrics.csv")
    DEFAULT_OUTPUT_DIR = Path("plots")

    parser = argparse.ArgumentParser(
        description="Generate plots for all Train/Val metric pairs in a metrics CSV file."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to the metrics CSV file. If omitted, you'll be prompted (default is"
        f" '{DEFAULT_CSV}').",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory where plots will be saved. If omitted, you'll be prompted (default is"
        f" '{DEFAULT_OUTPUT_DIR}').",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plots interactively in addition to saving them.",
    )

    args = parser.parse_args()

    csv_path: Path = args.csv or Path(_prompt_with_default("Path to metrics CSV file", str(DEFAULT_CSV)))
    output_dir: Path = args.output_dir or Path(
        _prompt_with_default("Directory to save plots", str(DEFAULT_OUTPUT_DIR))
    )

    generate_plots(csv_path, output_dir, show=args.show)


if __name__ == "__main__":
    main()
# Plot the losses
plt.figure(figsize=(8, 5))
plt.plot(epochs, train_loss, label='Train Loss', marker='o')
plt.plot(epochs, val_loss, label='Validation Loss', marker='x')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training vs Validation bal_acc (efficientnetb0-fold5)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
