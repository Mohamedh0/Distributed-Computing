"""Unified benchmark runner covering all required PDF experiments.

Supports two profiles:
- ``--profile quick``: Fast verification across K-Means, Graph Processing, and
  Monte Carlo (all 3 execution modes + scheduling + chunk sizes + fault recovery).
- ``--profile full``: Full PDF-scale experiments (K-Means 10K/100K/1M, chunk sizes
  100/1K/10K/50K, Graph densities across BFS/ShortestPath/PageRank/Centrality,
  Monte Carlo 100K/1M/10M).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.algorithms.graph import GraphAlgorithm
from src.algorithms.kmeans import KMeansAlgorithm
from src.algorithms.monte_carlo import MonteCarloAlgorithm
from src.history import ExperimentHistoryStore, export_to_csv, export_to_pdf_report
from src.models import ExecutionMode, ExperimentConfig, ExperimentRecord, SchedulingStrategy
from src.monitoring.metrics import build_comparison_summary, enrich_records_with_speedup
from src.visualization import generate_all_comparison_charts

PROFILES: dict[str, dict[str, Any]] = {
    "quick": {
        "kmeans_sizes": [2_000, 5_000],
        "kmeans_clusters": [4],
        "kmeans_chunk_sizes": [500, 2_000],
        "graph_configs": [
            ("bfs", 200, 600),
            ("page_rank", 200, 600),
            ("degree_centrality", 200, 1_200),
        ],
        "monte_carlo_sizes": [20_000, 50_000],
        "workers": 2,
    },
    "full": {
        "kmeans_sizes": [10_000, 100_000, 1_000_000],
        "kmeans_clusters": [3, 5, 10],
        "kmeans_chunk_sizes": [100, 1_000, 10_000, 50_000],
        "graph_configs": [
            ("bfs", 1_000, 3_000),
            ("shortest_path", 1_000, 3_000),
            ("page_rank", 1_000, 3_000),
            ("page_rank", 1_000, 15_000),
            ("degree_centrality", 1_000, 15_000),
        ],
        "monte_carlo_sizes": [100_000, 1_000_000, 10_000_000],
        "workers": 4,
    },
}


def run_benchmark_suite(
    profile: str = "quick",
    db_path: str | Path = "data/experiments.db",
    output_dir: str | Path = "reports",
    include_fault_demo: bool = True,
) -> list[ExperimentRecord]:
    """Execute the configured benchmark suite and export charts, CSV, PDF, and Markdown."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile '{profile}'. Choose 'quick' or 'full'.")

    spec = PROFILES[profile]
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    store = ExperimentHistoryStore(db_path=db_path)
    all_records: list[ExperimentRecord] = []
    n_workers = int(spec["workers"])

    kmeans = KMeansAlgorithm()
    graph_algo = GraphAlgorithm()
    mc_algo = MonteCarloAlgorithm()

    # 1. Problem 1: K-Means Clustering across dataset sizes (all 3 modes)
    for size in spec["kmeans_sizes"]:
        cfg = ExperimentConfig(
            algorithm=kmeans.name,
            mode=ExecutionMode.SEQUENTIAL,
            dataset_size=size,
            n_workers=n_workers,
            chunk_size=max(100, size // (n_workers * 2)),
            scheduling=SchedulingStrategy.DYNAMIC,
            load_balancing=True,
            random_seed=42,
            algorithm_params={
                "n_clusters": spec["kmeans_clusters"][0],
                "n_features": 4,
                "max_iter": 25,
                "tol": 1e-4,
            },
        )
        all_records.extend(kmeans.benchmark_all_modes(cfg, history_store=store))

    # 1b. Advanced: Static vs Dynamic scheduling & Chunk-Size Optimization on K-Means
    base_k_size = spec["kmeans_sizes"][0]
    for sched in (SchedulingStrategy.STATIC, SchedulingStrategy.DYNAMIC):
        cfg = ExperimentConfig(
            algorithm=kmeans.name,
            mode=ExecutionMode.MULTICORE,
            dataset_size=base_k_size,
            n_workers=n_workers,
            chunk_size=spec["kmeans_chunk_sizes"][0],
            scheduling=sched,
            load_balancing=True,
            random_seed=42,
            algorithm_params={"n_clusters": 4, "n_features": 4, "max_iter": 20, "tol": 1e-4},
        )
        _, rec = kmeans.run_experiment(cfg, notes=f"scheduling={sched.value}")
        store.save(rec)
        all_records.append(rec)

    for chunk_sz in spec["kmeans_chunk_sizes"]:
        cfg = ExperimentConfig(
            algorithm=kmeans.name,
            mode=ExecutionMode.MULTICORE,
            dataset_size=base_k_size,
            n_workers=n_workers,
            chunk_size=chunk_sz,
            scheduling=SchedulingStrategy.DYNAMIC,
            load_balancing=True,
            random_seed=42,
            algorithm_params={"n_clusters": 4, "n_features": 4, "max_iter": 20, "tol": 1e-4},
        )
        _, rec = kmeans.run_experiment(cfg, notes=f"chunk_size={chunk_sz}")
        store.save(rec)
        all_records.append(rec)

    # 1c. Advanced: Fault Tolerance Simulation & Recovery Demo (Distributed)
    if include_fault_demo:
        fault_cfg = ExperimentConfig(
            algorithm=kmeans.name,
            mode=ExecutionMode.DISTRIBUTED,
            dataset_size=base_k_size,
            n_workers=n_workers,
            chunk_size=max(100, base_k_size // (n_workers * 2)),
            scheduling=SchedulingStrategy.DYNAMIC,
            load_balancing=True,
            simulate_fault=True,
            random_seed=42,
            algorithm_params={"n_clusters": 4, "n_features": 4, "max_iter": 20, "tol": 1e-4},
        )
        _, rec = kmeans.run_experiment(fault_cfg, notes="fault_tolerance_demo")
        store.save(rec)
        all_records.append(rec)

    # 2. Problem 2: Graph Processing (all 3 modes)
    for operation, n_nodes, n_edges in spec["graph_configs"]:
        g_cfg = ExperimentConfig(
            algorithm=graph_algo.name,
            mode=ExecutionMode.SEQUENTIAL,
            dataset_size=n_nodes,
            n_workers=n_workers,
            chunk_size=max(50, n_nodes // (n_workers * 2)),
            scheduling=SchedulingStrategy.DYNAMIC,
            load_balancing=True,
            random_seed=42,
            algorithm_params={"operation": operation, "n_nodes": n_nodes, "n_edges": n_edges},
        )
        all_records.extend(graph_algo.benchmark_all_modes(g_cfg, history_store=store))

    # 3. Problem 3: Monte Carlo Simulation (all 3 modes)
    for n_sims in spec["monte_carlo_sizes"]:
        mc_cfg = ExperimentConfig(
            algorithm=mc_algo.name,
            mode=ExecutionMode.SEQUENTIAL,
            dataset_size=n_sims,
            n_workers=n_workers,
            chunk_size=max(1_000, n_sims // (n_workers * 4)),
            scheduling=SchedulingStrategy.DYNAMIC,
            load_balancing=True,
            random_seed=42,
            algorithm_params={
                "initial_value": 100_000.0,
                "confidence": 0.95,
                "weights": (0.5, 0.3, 0.2),
                "mean_returns": (0.07, 0.04, 0.02),
                "volatility": (0.18, 0.10, 0.05),
            },
        )
        all_records.extend(mc_algo.benchmark_all_modes(mc_cfg, history_store=store))

    # Enrich metrics and export all artifacts
    enrich_records_with_speedup(all_records)
    generate_all_comparison_charts(all_records, output_dir=out_root / "charts")
    export_to_csv(all_records, out_root / "experiments.csv")
    export_to_pdf_report(
        all_records,
        out_root / "performance_report.pdf",
        title=f"Distributed Computing Benchmark Report ({profile.upper()} Profile)",
        include_charts=True,
    )
    _write_markdown_summary(all_records, out_root / "benchmark_summary.md", profile)
    return all_records


def _write_markdown_summary(
    records: list[ExperimentRecord], output_path: Path, profile: str
) -> None:
    summary = build_comparison_summary(records)
    lines = [
        f"# Benchmark Results Summary (`{profile}` profile)",
        "",
        f"- **Total Experiment Runs:** {len(records)}",
        f"- **Fastest Overall Mode:** `{summary.get('fastest_mode') or 'N/A'}`",
        "",
        "## Execution Mode Overview",
        "",
        "| Mode | Runs | Avg Time (s) | Avg Speedup | Avg Efficiency (%) | Peak RAM (MB) | Worker Util (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode_val, stats in summary.get("modes", {}).items():
        sp = f"{stats['avg_speedup']:.2f}x" if stats["avg_speedup"] is not None else "N/A"
        eff = (
            f"{stats['avg_efficiency_percent']:.1f}%"
            if stats["avg_efficiency_percent"] is not None
            else "N/A"
        )
        lines.append(
            f"| {mode_val} | {stats['count']} | {stats['avg_execution_time_sec']:.4f} | "
            f"{sp} | {eff} | {stats['avg_peak_memory_mb']:.1f} | "
            f"{stats['avg_worker_utilization_percent']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Detailed Runs",
            "",
            "| ID | Algorithm | Mode | Size | Workers | Chunk | Time (s) | Speedup | OK/Fail | Notes |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |",
        ]
    )
    for rec in records:
        sp = f"{rec.metrics.speedup:.2f}x" if rec.metrics.speedup is not None else "-"
        lines.append(
            f"| `{rec.experiment_id}` | {rec.config.algorithm} | {rec.config.mode.value} | "
            f"{rec.config.dataset_size:,} | {rec.metrics.n_workers} | {rec.config.chunk_size:,} | "
            f"{rec.metrics.execution_time_sec:.4f} | {sp} | "
            f"{rec.metrics.completed_tasks}/{rec.metrics.failed_tasks} | {rec.notes} |"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the unified Distributed Computing benchmark suite."
    )
    parser.add_argument(
        "--profile",
        choices=["quick", "full"],
        default="quick",
        help="Benchmark scale: 'quick' for fast verification, 'full' for PDF-scale runs.",
    )
    parser.add_argument("--db", default="data/experiments.db", help="SQLite history DB path.")
    parser.add_argument("--out", default="reports", help="Output directory for charts/CSV/PDF.")
    args = parser.parse_args()

    print(f"Running unified benchmark suite (profile={args.profile})...", flush=True)
    records = run_benchmark_suite(profile=args.profile, db_path=args.db, output_dir=args.out)
    print(f"Completed {len(records)} runs. Reports saved to '{args.out}/'.")


if __name__ == "__main__":
    main()
