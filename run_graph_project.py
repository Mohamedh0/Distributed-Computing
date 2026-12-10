"""Run all four graph operations and compare the three execution modes."""

from copy import deepcopy
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from src.algorithms.graph import GraphAlgorithm
from src.history import ExperimentHistoryStore, export_to_csv, export_to_pdf_report
from src.models import ExecutionMode, ExperimentConfig, SchedulingStrategy
from src.visualization import generate_all_comparison_charts


def main() -> None:
    Path("data").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    run_id = datetime.now().strftime("graph_run_%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    run_dir = Path("reports") / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    algorithm = GraphAlgorithm()
    config = ExperimentConfig(
        algorithm=algorithm.name,
        mode=ExecutionMode.SEQUENTIAL,
        dataset_size=500,
        n_workers=4,
        chunk_size=100,
        scheduling=SchedulingStrategy.DYNAMIC,
        random_seed=42,
        algorithm_params={
            "operation": "bfs",
            "n_nodes": 500,
            "n_edges": 1500,
            "start_node": 0,
            "target_node": 499,
            "max_iterations": 100,
        },
    )
    graph = algorithm.prepare_data(config)
    store = ExperimentHistoryStore("data/graph_experiments.db")
    all_records = []

    for operation in ("bfs", "shortest_path", "degree_centrality", "page_rank"):
        operation_config = deepcopy(config)
        operation_config.algorithm_params["operation"] = operation
        records = algorithm.benchmark_all_modes(
            operation_config,
            data=graph,
            history_store=store,
        )
        all_records.extend(records)
        generate_all_comparison_charts(
            records,
            output_dir=run_dir / operation / "charts",
        )
        export_to_pdf_report(
            records,
            run_dir / operation / f"{operation}_performance_report.pdf",
            title=f"Graph Processing - {operation.replace('_', ' ').title()}",
        )
        print(f"Completed {operation}: {len(records)} execution modes", flush=True)

    export_to_csv(all_records, run_dir / "graph_experiments.csv")
    print(f"Graph reports saved under {run_dir}.", flush=True)


if __name__ == "__main__":
    main()
