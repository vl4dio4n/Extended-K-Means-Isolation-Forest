import os
import scipy.io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class DatasetAnalyzer:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.stats = []
        self.loaded_data = {}

    def analyze_all(self, datasets):
        print(f"--- Analyzing Datasets in {self.data_dir} ---")
        for filename, ds_name in datasets.items():
            filepath = os.path.join(self.data_dir, filename)
            if not os.path.exists(filepath):
                print(f"[Warning] File not found: {filename}")
                continue

            try:
                mat = scipy.io.loadmat(filepath)
                X = mat["X"]
                y = mat["y"].ravel()

                n_samples, n_features = X.shape
                n_anomalies = np.sum(y == 1)
                contamination = n_anomalies / n_samples

                self.loaded_data[ds_name] = (X, y, contamination)

                self.stats.append(
                    {
                        "Dataset": ds_name,
                        "Samples": n_samples,
                        "Features": n_features,
                        "Anomalies": n_anomalies,
                        "Contamination": contamination,
                    }
                )
                print(
                    f"Loaded {ds_name}: {n_samples} samples, {n_features} feats, {contamination:.2%} outliers"
                )

            except Exception as e:
                print(f"[Error] Failed to load {filename}: {e}")

        return pd.DataFrame(self.stats)

    def plot_stats_table(self, filepath):
        if not self.stats:
            return

        df = pd.DataFrame(self.stats)
        df_disp = df.copy()
        df_disp["Contamination"] = df_disp["Contamination"].apply(lambda x: f"{x:.2%}")

        fig, ax = plt.subplots(figsize=(12, len(df) * 0.5 + 1))
        ax.axis("tight")
        ax.axis("off")
        table = ax.table(
            cellText=df_disp.values,
            colLabels=df_disp.columns,
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        plt.title("Benchmark Datasets Overview", fontweight="bold", y=1.0)
        plt.savefig(filepath, bbox_inches="tight")
        plt.show()
