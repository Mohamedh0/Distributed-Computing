"""Run either K-Means or Graph Processing through one selectable launcher."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from src.algorithms.graph import GraphAlgorithm
from src.algorithms.kmeans import KMeansAlgorithm
from src.history import ExperimentHistoryStore, export_to_csv, export_to_pdf_report
from src.models import ExecutionMode, ExperimentConfig, SchedulingStrategy
from src.visualization import generate_all_comparison_charts


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Choose K-Means or Graph Processing and benchmark all execution modes."
    )
    parser.add_argument("--algorithm", choices=("kmeans", "graph"))
    parser.add_argument(
        "--operation",
        choices=("bfs", "shortest_path", "degree_centrality", "page_rank"),
        help="Graph operation; defaults to an interactive choice or BFS.",
    )
    parser.add_argument("--size", type=int, help="K-Means point count or graph node count.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _choose_algorithm(requested: str | None) -> str:
    if requested:
        return requested

    print("Choose a project:")
    print("1. K-Means")
    print("2. Graph Processing")
    choice = input("Enter 1 or 2: ").strip()
    if choice == "1":
        return "kmeans"
    if choice == "2":
        return "graph"
    raise SystemExit("Please choose 1 or 2.")


def _choose_graph_operation(requested: str | None) -> str:
    if requested:
        return requested

    print("Choose a graph operation:")
    print("1. BFS")
    print("2. Shortest Path")
    print("3. Degree Centrality")
    print("4. PageRank")
    operations = {
        "1": "bfs",
        "2": "shortest_path",
        "3": "degree_centrality",
        "4": "page_rank",
    }
    choice = input("Enter 1, 2, 3, or 4: ").strip()
    if choice not in operations:
        raise SystemExit("Please choose 1, 2, 3, or 4.")
    return operations[choice]


def main() -> None:
    args = _parse_args()
    selected = _choose_algorithm(args.algorithm)
    operation = _choose_graph_operation(args.operation) if selected == "graph" else None

    if selected == "kmeans":
        algorithm = KMeansAlgorithm()
        size = args.size if args.size is not None else 2_000
        chunk_size = args.chunk_size if args.chunk_size is not None else 500
        params = {
            "n_clusters": 5,
            "n_features": 4,
            "max_iter": 50,
            "tol": 1e-4,
        }
    else:
        algorithm = GraphAlgorithm()
        size = args.size if args.size is not None else 500
        chunk_size = args.chunk_size if args.chunk_size is not None else 100
        params = {
            "operation": operation,
            "n_nodes": size,
            "n_edges": min(3 * size, size * (size - 1) // 2),
            "start_node": 0,
            "target_node": max(0, size - 1),
            "max_iterations": 100,
        }

    config = ExperimentConfig(
        algorithm=algorithm.name,
        mode=ExecutionMode.SEQUENTIAL,
        dataset_size=size,
        n_workers=max(1, args.workers),
        chunk_size=max(1, chunk_size),
        scheduling=SchedulingStrategy.DYNAMIC,
        load_balancing=True,
        random_seed=args.seed,
        algorithm_params=params,
    )
    data = algorithm.prepare_data(config)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    run_name = f"{selected}_{operation or 'benchmark'}_{run_id}"
    run_dir = Path("reports") / "combined_runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    history = ExperimentHistoryStore("data/combined_experiments.db")
    records = algorithm.benchmark_all_modes(
        config,
        data=data,
        history_store=history,
    )

    generate_all_comparison_charts(records, output_dir=run_dir / "charts")
    export_to_csv(records, run_dir / "experiments.csv")
    report_title = (
        f"Graph Processing - {operation.replace('_', ' ').title()}"
        if operation
        else "K-Means Clustering"
    )
    export_to_pdf_report(
        records,
        run_dir / "performance_report.pdf",
        title=report_title,
    )

    print(f"Completed {algorithm.name}: {len(records)} execution modes.", flush=True)
    for record in records:
        print(
            f"{record.config.mode.display_name}: "
            f"{record.metrics.execution_time_sec:.4f}s",
            flush=True,
        )
    print(f"Reports saved under {run_dir}.", flush=True)


if __name__ == "__main__":
    main()
