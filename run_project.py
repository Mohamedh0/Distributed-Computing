from pathlib import Path

from src.algorithms.kmeans import KMeansAlgorithm
from src.history import (
    ExperimentHistoryStore,
    export_to_csv,
    export_to_pdf_report,
)
from src.models import ExecutionMode, ExperimentConfig, SchedulingStrategy
from src.visualization import generate_all_comparison_charts


def main():
    print("Starting K-Means benchmark...", flush=True)

    Path("data").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    store = ExperimentHistoryStore("data/experiments.db")
    algo = KMeansAlgorithm()

    config = ExperimentConfig(
        algorithm="K-Means Clustering",
        mode=ExecutionMode.SEQUENTIAL,
        dataset_size=2000,
        n_workers=4,
        chunk_size=500,
        scheduling=SchedulingStrategy.DYNAMIC,
        load_balancing=True,
        random_seed=42,
        algorithm_params={
            "n_clusters": 5,
            "n_features": 4,
            "max_iter": 20,
            "tol": 1e-4,
        },
    )

    print("Running Sequential, Multi-Core, and Distributed...", flush=True)
    records = algo.benchmark_all_modes(config, history_store=store)

    print(f"Benchmark completed. Records: {len(records)}", flush=True)

    print("Generating comparison charts...", flush=True)
    generate_all_comparison_charts(records, output_dir="reports/charts")

    print("Exporting CSV...", flush=True)
    export_to_csv(records, "reports/experiments.csv")

    print("Exporting PDF...", flush=True)
    export_to_pdf_report(records, "reports/performance_report.pdf")

    print("\nAll tasks completed!")
    print("Check the reports folder for your results.")


if __name__ == "__main__":
    main()
