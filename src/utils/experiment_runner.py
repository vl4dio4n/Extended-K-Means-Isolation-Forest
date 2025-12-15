import os
import time
import pandas as pd

from pyod.models.iforest import IForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from models.generalized_isolation_forest import GIF
from models.extended_isolation_forest import EIF
from models.kmeans_isolation_forest import KMeansIF
from models.extended_kmeans_isolation_forest import ExtendedKMeansIF


class ExperimentRunner:
    def __init__(self, analyzer, results_file):
        self.analyzer = analyzer
        self.results_file = results_file

        if not os.path.exists(self.results_file):
            pd.DataFrame(
                columns=["Dataset", "Model", "Trial", "ROC-AUC", "PR-AUC", "Time (s)"]
            ).to_csv(self.results_file, index=False)

    def get_models(self, seed, contamination, n_features):
        contam = min(0.5, contamination)
        if contam <= 0:
            contam = 0.01

        return {
            "Standard IF": IForest(
                n_estimators=100, contamination=contam, random_state=seed, n_jobs=-1
            ),
            "Generalized IF": GIF(
                n_estimators=100, contamination=contam, random_state=seed
            ),
            "Extended IF": EIF(
                n_estimators=100,
                extension_level=1,
                contamination=contam,
                random_state=seed,
            ),
            "K-Means IF": KMeansIF(
                n_estimators=20,
                extension_level=0,
                max_k=4,
                min_radius=0.1,
                contamination=contam,
                random_state=seed,
            ),
            "K-Means IF Random Hyperplane": KMeansIF(
                n_estimators=20,
                extension_level=n_features - 1,
                max_k=5,
                min_radius=0.1,
                contamination=contam,
                random_state=seed,
            ),
            "Extended K-Means IF": ExtendedKMeansIF(
                n_estimators=20,
                extension_level=n_features - 1,
                max_k=5,
                min_radius=0.1,
                contamination=contam,
                random_state=seed,
            ),
        }

    def append_result(self, result_dict):
        df = pd.DataFrame([result_dict])
        df.to_csv(self.results_file, mode="a", header=False, index=False)

    def run(self, test_size=0.2, n_trials=50, start_trial=0, random_state_base=42):
        if not self.analyzer.loaded_data:
            print("No data loaded. Run analyzer.analyze_all() first.")
            return

        print(f"\n--- Starting Benchmark ({n_trials} trials per dataset) ---")
        print(f"Results will be appended to: {self.results_file}")

        for ds_name, (X, y, contamination) in self.analyzer.loaded_data.items():
            print(f"\n>> Dataset: {ds_name} (Contam: {contamination:.4f})")

            for i in range(start_trial, n_trials):
                seed = random_state_base + i
                print(f"   [Trial {i + 1}/{n_trials}] Seed: {seed}")

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=seed, stratify=y
                )

                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_test = scaler.transform(X_test)
                n_features = X_train.shape[1]

                models = self.get_models(seed, contamination, n_features)

                for model_name, clf in models.items():
                    print(f"      Training {model_name}...", end="", flush=True)

                    start_time = time.time()
                    try:
                        clf.fit(X_train)
                        train_time = time.time() - start_time

                        scores = clf.decision_function(X_test)

                        roc = roc_auc_score(y_test, scores)
                        pr = average_precision_score(y_test, scores)

                        result = {
                            "Dataset": ds_name,
                            "Model": model_name,
                            "Trial": i,
                            "ROC-AUC": roc,
                            "PR-AUC": pr,
                            "Time (s)": train_time,
                        }

                        self.append_result(result)

                        print(f" Done. ({train_time:.3f}s | ROC: {roc:.3f})")

                    except Exception as e:
                        print(f" FAILED: {e}")
