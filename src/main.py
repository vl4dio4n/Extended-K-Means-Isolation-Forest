import os

from pyod.models.iforest import IForest
from utils.synthetic_data_generator import SyntheticDataGenerator
from utils.dataset_analyzer import DatasetAnalyzer
from utils.experiment_runner import ExperimentRunner
from utils.benchmark_utils import generate_benchmark_plots
from models.generalized_isolation_forest import GIF
from models.extended_isolation_forest import EIF
from models.kmeans_isolation_forest import KMeansIF
from models.extended_kmeans_isolation_forest import ExtendedKMeansIF
from visualizers.heatmaps_generator import heatmap_generator
from visualizers.visualizer import Visualizer


OUT_DIR = "../results"
os.makedirs(OUT_DIR, exist_ok=True)

RESULTS_FILE = "benchmark_results_raw.csv"
DATASETS_DIR = "../datasets"
N_TRIALS = 50
TEST_SIZE = 0.2
RANDOM_STATE_BASE = 42

DATASETS_MAP = {
    "aloi.mat": "Aloi",
    "annthyroid.mat": "ANN Thyroid",
    "breastcancer.mat": "Breast Cancer",
    "cardio.mat": "Cardio",
    "cover.mat": "Forest Cover",
    "ionosphere.mat": "Ionosphere",
    "letter.mat": "Letter",
    "mammography.mat": "Mammography",
    "penglobal.mat": "Pen Global",
    "penlocal.mat": "Pen Local",
    "satellite.mat": "Satellite",
    "shuttle.mat": "Shuttle",
    "speech.mat": "Speech",
}


if __name__ == "__main__":
    n_samples = 2000
    datasets = {
        "single_blob": SyntheticDataGenerator.blobs(
            n_samples=n_samples, centers=[[0, 0]]
        ),
        "double_blob": SyntheticDataGenerator.blobs(
            n_samples=n_samples, centers=[[-4, 10], [10, 0]], cluster_std=[1.5, 1.5]
        ),
        "sinusoidal": SyntheticDataGenerator.sinusoidal(n_samples=n_samples),
        "spiral": SyntheticDataGenerator.vertical_spiral(n_samples=n_samples),
        "spring-radius=4_0_climb_speed=2_5": SyntheticDataGenerator.looped_spring(
            n_samples=n_samples
        ),
        "spring-radius=3_0_climb_speed=1_5": SyntheticDataGenerator.looped_spring(
            n_samples=n_samples, radius=3.0, climb_speed=1.0
        ),
    }

    benchmark_datasets = {
        "aloi.mat": "Aloi",
        "annthyroid.mat": "ANN Thyroid",
        "breastcancer.mat": "Breast Cancer",
        "cardio.mat": "Cardio",
        "cover.mat": "Forest Cover",
        "ionosphere.mat": "Ionosphere",
        "letter.mat": "Letter",
        "mammography.mat": "Mammography",
        "penglobal.mat": "Pen Global",
        "penlocal.mat": "Pen Local",
        "satellite.mat": "Satellite",
        "shuttle.mat": "Shuttle",
        "speech.mat": "Speech",
    }

    models = {
        "Standard IF (PyOD)": lambda: IForest(n_estimators=100, random_state=41),
        "Generalized IF": lambda: GIF(n_estimators=100, random_state=41),
        "Extended IF": lambda: EIF(
            n_estimators=100, extension_level=1, random_state=41
        ),
        "K-Means IF k=0": lambda: KMeansIF(
            n_estimators=10, extension_level=0, max_k=5, random_state=41
        ),
        "K-Means IF k=1": lambda: KMeansIF(
            n_estimators=10, extension_level=1, max_k=5, random_state=41
        ),
        "Extended K-Means IF": lambda: ExtendedKMeansIF(
            n_estimators=10, extension_level=1, max_k=5, min_radius=0.1, random_state=41
        ),
    }

    heatmap_generator(
        models, datasets, resolution=100, filepath=os.path.join(OUT_DIR, "heatmap.jpg")
    )
    for target_dataset in datasets:
        filepath = os.path.join(OUT_DIR, f"iforest-{target_dataset}")
        Visualizer.visualize_detailed_grid(
            models,
            datasets[target_dataset],
            target_dataset,
            tree_depth=8,
            filepath=filepath,
            top_k=100,
        )

    analyzer = DatasetAnalyzer(DATASETS_DIR)
    df_stats = analyzer.analyze_all(benchmark_datasets)

    results_path = os.path.join(OUT_DIR, RESULTS_FILE)

    if not df_stats.empty:
        analyzer.plot_stats_table(os.path.join(OUT_DIR, "dataset_stats.png"))

        runner = ExperimentRunner(analyzer, results_path)
        runner.run(
            test_size=TEST_SIZE,
            n_trials=N_TRIALS,
            start_trial=0,
            random_state_base=RANDOM_STATE_BASE,
        )

        print("\nBenchmark complete. Results saved incrementally.")
    else:
        print("No datasets loaded. Please check your 'datasets' folder.")

    generate_benchmark_plots(OUT_DIR, results_path)
