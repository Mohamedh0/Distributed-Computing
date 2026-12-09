"""Section 5: Performance Comparison charts comparing Sequential, Multi-Core, and Distributed modes.

Uses object-oriented ``matplotlib.figure.Figure`` + ``FigureCanvasAgg`` so charts
work cleanly in headless scripts, PDF report generation, pytest, or any desktop
GUI framework (Tkinter / PySide6 / PyQt6) without global pyplot state leaks.
"""

from __future__ import annotations

import io
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.models import ExecutionMode, ExperimentRecord
from src.monitoring.metrics import compute_scalability, enrich_records_with_speedup

MODE_ORDER = [
    ExecutionMode.SEQUENTIAL,
    ExecutionMode.MULTICORE,
    ExecutionMode.DISTRIBUTED,
]

MODE_COLORS: dict[str, str] = {
    ExecutionMode.SEQUENTIAL.value: "#3B82F6",   # Blue
    ExecutionMode.MULTICORE.value: "#10B981",    # Emerald
    ExecutionMode.DISTRIBUTED.value: "#F59E0B",  # Amber
}


def _create_figure(figsize: tuple[float, float] = (7.2, 4.4), dpi: int = 120) -> Figure:
    fig = Figure(figsize=figsize, dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def _group_by_mode(records: list[ExperimentRecord]) -> dict[ExecutionMode, list[ExperimentRecord]]:
    grouped: dict[ExecutionMode, list[ExperimentRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.config.mode].append(rec)
    return grouped


def _present_modes(grouped: dict[ExecutionMode, list[ExperimentRecord]]) -> list[ExecutionMode]:
    return [m for m in MODE_ORDER if grouped.get(m)]


def figure_to_png_bytes(fig: Figure, dpi: int = 150) -> bytes:
    """Render a Matplotlib ``Figure`` to PNG bytes."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def plot_execution_time_comparison(
    records: list[ExperimentRecord],
    title: str = "Execution Time Comparison (Sequential vs Multi-Core vs Distributed)",
) -> Figure:
    """Generate a bar chart comparing average execution times across execution modes."""
    fig = _create_figure()
    ax = fig.add_subplot(111)

    grouped = _group_by_mode(records)
    modes = _present_modes(grouped)
    if not modes:
        ax.text(0.5, 0.5, "No experiment data available", ha="center", va="center")
        ax.set_title(title)
        return fig

    labels = [m.display_name for m in modes]
    values = [
        sum(r.metrics.execution_time_sec for r in grouped[m]) / len(grouped[m]) for m in modes
    ]
    colors = [MODE_COLORS[m.value] for m in modes]

    bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor="#1F2937", linewidth=0.8)
    ax.set_ylabel("Execution Time (seconds)")
    ax.set_title(title, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.4f}s",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def plot_speedup_comparison(
    records: list[ExperimentRecord],
    title: str = "Speedup Comparison (S = T_seq / T_par)",
) -> Figure:
    """Generate a speedup comparison chart across execution modes."""
    enrich_records_with_speedup(records)
    fig = _create_figure()
    ax = fig.add_subplot(111)

    grouped = _group_by_mode(records)
    modes = _present_modes(grouped)
    if not modes:
        ax.text(0.5, 0.5, "No experiment data available", ha="center", va="center")
        ax.set_title(title)
        return fig

    labels: list[str] = []
    values: list[float] = []
    colors: list[str] = []
    max_workers = 1

    for m in modes:
        speedups = [r.metrics.speedup for r in grouped[m] if r.metrics.speedup is not None]
        if not speedups:
            continue
        labels.append(m.display_name)
        values.append(sum(speedups) / len(speedups))
        colors.append(MODE_COLORS[m.value])
        max_workers = max(max_workers, max(r.metrics.n_workers for r in grouped[m]))

    if not labels:
        ax.text(0.5, 0.5, "Sequential baseline required for speedup", ha="center", va="center")
        ax.set_title(title)
        return fig

    bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor="#1F2937", linewidth=0.8)
    ax.axhline(1.0, color="#6B7280", linestyle=":", linewidth=1.2, label="Baseline (1.0x)")
    if max_workers > 1:
        ax.axhline(
            float(max_workers),
            color="#EF4444",
            linestyle="--",
            linewidth=1.2,
            label=f"Ideal Linear ({max_workers}x)",
        )

    ax.set_ylabel("Speedup (x)")
    ax.set_title(title, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=8)

    for bar, val in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.2f}x",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def plot_efficiency_comparison(
    records: list[ExperimentRecord],
    title: str = "Parallel Efficiency Comparison (E = S / P)",
) -> Figure:
    """Generate a parallel efficiency (%) comparison chart across modes."""
    enrich_records_with_speedup(records)
    fig = _create_figure()
    ax = fig.add_subplot(111)

    grouped = _group_by_mode(records)
    modes = _present_modes(grouped)

    labels: list[str] = []
    values: list[float] = []
    colors: list[str] = []

    for m in modes:
        effs = [r.metrics.efficiency * 100.0 for r in grouped[m] if r.metrics.efficiency is not None]
        if not effs:
            continue
        labels.append(m.display_name)
        values.append(sum(effs) / len(effs))
        colors.append(MODE_COLORS[m.value])

    if not labels:
        ax.text(0.5, 0.5, "Sequential baseline required for efficiency", ha="center", va="center")
        ax.set_title(title)
        return fig

    bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor="#1F2937", linewidth=0.8)
    ax.axhline(100.0, color="#EF4444", linestyle="--", linewidth=1.2, label="Ideal (100%)")
    ax.set_ylabel("Parallel Efficiency (%)")
    ax.set_title(title, fontweight="bold", pad=12)
    ax.set_ylim(0, max(115.0, max(values) * 1.15))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8)

    for bar, val in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def plot_scalability(
    records: list[ExperimentRecord],
    x_axis: str = "dataset_size",
    title: str | None = None,
) -> Figure:
    """Generate a scalability line chart across ``dataset_size`` or ``n_workers``."""
    fig = _create_figure()
    ax = fig.add_subplot(111)

    chart_title = title or (
        "Scalability: Execution Time vs Dataset Size"
        if x_axis == "dataset_size"
        else "Scalability: Execution Time vs Number of Workers"
    )

    series = compute_scalability(records, x_axis=x_axis)
    if not series:
        ax.text(0.5, 0.5, "No scalability data available", ha="center", va="center")
        ax.set_title(chart_title)
        return fig

    for mode in MODE_ORDER:
        pts = series.get(mode.value)
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(
            xs,
            ys,
            marker="o",
            linewidth=2.0,
            markersize=6,
            color=MODE_COLORS[mode.value],
            label=mode.display_name,
        )

    if x_axis == "dataset_size":
        is_graph = any("Graph Processing" in record.config.algorithm for record in records)
        x_label = "Dataset Size (nodes)" if is_graph else "Dataset Size (points)"
    else:
        x_label = "Number of Workers"
    ax.set_xlabel(x_label)
    ax.set_ylabel("Execution Time (seconds)")
    ax.set_title(chart_title, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    return fig


def plot_memory_comparison(
    records: list[ExperimentRecord],
    title: str = "Memory Consumption Comparison (Peak vs Average RAM)",
) -> Figure:
    """Generate a grouped bar chart comparing Peak and Average memory (MB) across modes."""
    fig = _create_figure()
    ax = fig.add_subplot(111)

    grouped = _group_by_mode(records)
    modes = _present_modes(grouped)
    if not modes:
        ax.text(0.5, 0.5, "No memory data available", ha="center", va="center")
        ax.set_title(title)
        return fig

    labels = [m.display_name for m in modes]
    avg_mem = [
        sum(r.metrics.avg_memory_mb for r in grouped[m]) / len(grouped[m]) for m in modes
    ]
    peak_mem = [
        sum(r.metrics.peak_memory_mb for r in grouped[m]) / len(grouped[m]) for m in modes
    ]

    x = np.arange(len(labels))
    width = 0.35

    b1 = ax.bar(x - width / 2, avg_mem, width, label="Avg RAM (MB)", color="#60A5FA")
    b2 = ax.bar(x + width / 2, peak_mem, width, label="Peak RAM (MB)", color="#2563EB")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Memory (MB)")
    ax.set_title(title, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=8)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    return fig


def plot_worker_utilization(
    records: list[ExperimentRecord],
    title: str = "Worker Utilization Comparison (%)",
) -> Figure:
    """Generate a bar chart comparing average worker utilization across execution modes."""
    fig = _create_figure()
    ax = fig.add_subplot(111)

    grouped = _group_by_mode(records)
    modes = _present_modes(grouped)
    if not modes:
        ax.text(0.5, 0.5, "No worker utilization data available", ha="center", va="center")
        ax.set_title(title)
        return fig

    labels = [m.display_name for m in modes]
    values = [
        sum(r.metrics.worker_utilization_percent for r in grouped[m]) / len(grouped[m])
        for m in modes
    ]
    colors = [MODE_COLORS[m.value] for m in modes]

    bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor="#1F2937", linewidth=0.8)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Worker Utilization (%)")
    ax.set_title(title, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def plot_task_distribution(
    record: ExperimentRecord,
    title: str | None = None,
) -> Figure:
    """Visualize tasks completed and execution time per worker for a single experiment."""
    fig = _create_figure(figsize=(7.6, 4.4))
    chart_title = title or f"Task Distribution Across Workers ({record.config.mode.display_name})"

    stats = record.metrics.worker_stats
    if not stats:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "No per-worker task statistics recorded", ha="center", va="center")
        ax.set_title(chart_title)
        return fig

    ax1 = fig.add_subplot(111)
    ax2 = ax1.twinx()

    worker_labels = [
        w.worker_id if len(w.worker_id) <= 18 else f"...{w.worker_id[-15:]}" for w in stats
    ]
    tasks = [w.tasks_completed for w in stats]
    times = [w.total_task_time_sec for w in stats]
    x = np.arange(len(worker_labels))

    ax1.bar(x - 0.18, tasks, width=0.36, color="#10B981", label="Tasks Completed")
    ax2.bar(x + 0.18, times, width=0.36, color="#6366F1", label="Task Time (s)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(worker_labels, rotation=15, ha="right", fontsize=8)
    ax1.set_ylabel("Tasks Completed", color="#059669")
    ax2.set_ylabel("Total Task Time (s)", color="#4F46E5")
    ax1.set_title(chart_title, fontweight="bold", pad=12)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    fig.tight_layout()
    return fig


def plot_overhead_breakdown(
    records: list[ExperimentRecord],
    title: str = "Compute Time vs Communication & Task Creation Overhead",
) -> Figure:
    """Stacked bar chart comparing compute time and overhead across execution modes."""
    fig = _create_figure()
    ax = fig.add_subplot(111)

    grouped = _group_by_mode(records)
    modes = _present_modes(grouped)
    if not modes:
        ax.text(0.5, 0.5, "No overhead data available", ha="center", va="center")
        ax.set_title(title)
        return fig

    labels = [m.display_name for m in modes]
    compute = np.array(
        [sum(r.metrics.compute_time_sec for r in grouped[m]) / len(grouped[m]) for m in modes]
    )
    comm = np.array(
        [
            sum(r.metrics.communication_overhead_sec for r in grouped[m]) / len(grouped[m])
            for m in modes
        ]
    )
    creation = np.array(
        [
            sum(r.metrics.task_creation_overhead_sec for r in grouped[m]) / len(grouped[m])
            for m in modes
        ]
    )

    ax.bar(labels, compute, label="Compute Time", color="#10B981", width=0.52)
    ax.bar(labels, comm, bottom=compute, label="Communication Overhead", color="#F59E0B", width=0.52)
    ax.bar(
        labels,
        creation,
        bottom=compute + comm,
        label="Task Creation Overhead",
        color="#EF4444",
        width=0.52,
    )

    ax.set_ylabel("Time (seconds)")
    ax.set_title(title, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def generate_all_comparison_charts(
    records: list[ExperimentRecord],
    output_dir: str | Path | None = None,
) -> dict[str, Figure]:
    """Generate the complete Performance Comparison chart suite.

    If ``output_dir`` is provided, each chart is also saved as ``<name>.png``.
    """
    enrich_records_with_speedup(records)

    charts: dict[str, Figure] = {
        "execution_time": plot_execution_time_comparison(records),
        "speedup": plot_speedup_comparison(records),
        "efficiency": plot_efficiency_comparison(records),
        "scalability_dataset_size": plot_scalability(records, x_axis="dataset_size"),
        "memory_consumption": plot_memory_comparison(records),
        "worker_utilization": plot_worker_utilization(records),
        "overhead_breakdown": plot_overhead_breakdown(records),
    }

    # Pick the richest parallel/distributed record for task distribution chart
    parallel_records = [
        r for r in records if r.config.mode != ExecutionMode.SEQUENTIAL and r.metrics.worker_stats
    ]
    if parallel_records:
        charts["task_distribution"] = plot_task_distribution(parallel_records[-1])
    elif records:
        charts["task_distribution"] = plot_task_distribution(records[-1])

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        for name, fig in charts.items():
            fig.savefig(out_path / f"{name}.png", dpi=150, bbox_inches="tight")

    return charts
