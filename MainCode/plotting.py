import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from pathlib import Path


def plot_true_vs_pred(
    df_true,
    df_pred,
    dates=None,
    title_prefix="Validation",
    figsize=(12, 3),
):
    cols = df_true.columns.tolist()
    n = len(cols)
    figure = plt.figure(figsize=(14, 3 * n))
    for i, col in enumerate(cols):
        plt.subplot(n, 1, i + 1)
        if dates is not None:
            plt.plot(dates, df_true[col].values, label=f"{col} (True)", color="blue")
            plt.plot(
                dates,
                df_pred[col].values,
                label=f"{col} (Pred)",
                color="red",
                alpha=0.8,
            )
            plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator())
            plt.gca().xaxis.set_major_formatter(
                mdates.ConciseDateFormatter(mdates.AutoDateLocator())
            )
            plt.gcf().autofmt_xdate()
        else:
            plt.plot(df_true[col].values, label=f"{col} (True)", color="blue")
            plt.plot(
                df_pred[col].values,
                label=f"{col} (Pred)",
                color="red",
                alpha=0.8,
            )
        plt.title(f"{title_prefix} — {col}")
        plt.legend()
        plt.grid(True)
    plt.tight_layout()
    output_dir = Path(__file__).with_name("plots")
    output_dir.mkdir(exist_ok=True)
    figure.savefig(output_dir / "validation.png", dpi=150, bbox_inches="tight")
    plt.show()
