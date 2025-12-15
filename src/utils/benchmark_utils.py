import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def aggregate_results(df):
    grouped = df.groupby(["Dataset", "Model"])

    def ci_lower(x):
        return np.percentile(x, 2.5)

    def ci_upper(x):
        return np.percentile(x, 97.5)

    metrics = ["ROC-AUC", "PR-AUC", "Time (s)"]

    agg_funcs = {metric: ["mean", ci_lower, ci_upper] for metric in metrics}

    summary = grouped.agg(agg_funcs)
    return summary


def plot_metric_comparison(summary_df, metric_name, output_filename):
    data = summary_df[metric_name]

    datasets = data.index.get_level_values("Dataset").unique().tolist()
    models = data.index.get_level_values("Model").unique().tolist()

    fig, ax = plt.subplots(figsize=(10, len(datasets) * 0.8 + 2))

    n_models = len(models)
    bar_height = 0.6
    offset_step = bar_height / n_models
    start_offset = -(bar_height / 2) + (offset_step / 2)

    colors = plt.cm.tab10(np.linspace(0, 1, n_models))

    y_positions = np.arange(len(datasets))

    for i, model in enumerate(models):
        means = []
        err_lower = []
        err_upper = []
        valid_y = []

        for j, ds in enumerate(datasets):
            if (ds, model) in data.index:
                row = data.loc[(ds, model)]
                mean = row["mean"]
                lower = row["ci_lower"]
                upper = row["ci_upper"]

                means.append(mean)
                el = max(0.0, mean - lower)
                eu = max(0.0, upper - mean)

                err_lower.append(el)
                err_upper.append(eu)
                valid_y.append(y_positions[j])

        if not means:
            continue

        current_offset = start_offset + (i * offset_step)
        y_plot = np.array(valid_y) + current_offset

        ax.errorbar(
            means,
            y_plot,
            xerr=[err_lower, err_upper],
            fmt="o",
            color=colors[i],
            label=model,
            capsize=4,
            elinewidth=1.5,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(datasets, fontsize=10)
    ax.set_xlabel(metric_name, fontsize=12)
    ax.set_title(
        f"Model Comparison: {metric_name} (Mean & 95% CI)", fontsize=14, pad=15
    )

    ax.grid(True, axis="x", linestyle="--", alpha=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=True)

    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(output_filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Plot saved to {output_filename}")


def generate_benchmark_plots(out_dir, results_file):
    if not os.path.exists(results_file):
        print(f"Error: Results file not found at {results_file}")
        print("Please run 'benchmark_experiments.py' first to generate results.")
        return

    print(f"Loading results from {results_file}...")
    df = pd.read_csv(results_file)

    if df.empty:
        print("Dataset is empty.")
        return

    print("Aggregating statistics...")
    summary = aggregate_results(df)

    print(summary.head())

    print("Generating plots...")
    plot_metric_comparison(
        summary, "ROC-AUC", os.path.join(out_dir, "benchmark_roc_auc.png")
    )
    plot_metric_comparison(
        summary, "PR-AUC", os.path.join(out_dir, "benchmark_pr_auc.png")
    )
    plot_metric_comparison(
        summary, "Time (s)", os.path.join(out_dir, "benchmark_time.png")
    )

    print("Done.")
