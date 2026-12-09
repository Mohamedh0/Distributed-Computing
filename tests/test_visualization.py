"""Tests for Section 5: Performance Comparison charts."""

from __future__ import annotations

from pathlib import Path

from matplotlib.figure import Figure

from src.models import ExperimentRecord
from src.visualization.comparison_charts import (
    figure_to_png_bytes,
    generate_all_comparison_charts,
    plot_efficiency_comparison,
    plot_execution_time_comparison,
    plot_memory_comparison,
    plot_overhead_breakdown,
    plot_scalability,
    plot_speedup_comparison,
    plot_task_distribution,
    plot_worker_utilization,
)


def test_all_individual_charts_render_to_png(
    sample_experiment_records: list[ExperimentRecord],
) -> None:
    figs = [
        plot_execution_time_comparison(sample_experiment_records),
        plot_speedup_comparison(sample_experiment_records),
        plot_efficiency_comparison(sample_experiment_records),
        plot_scalability(sample_experiment_records, x_axis="dataset_size"),
        plot_scalability(sample_experiment_records, x_axis="n_workers"),
        plot_memory_comparison(sample_experiment_records),
        plot_worker_utilization(sample_experiment_records),
        plot_overhead_breakdown(sample_experiment_records),
        plot_task_distribution(sample_experiment_records[1]),
    ]

    for fig in figs:
        assert isinstance(fig, Figure)
        png = figure_to_png_bytes(fig)
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(png) > 1000


def test_generate_all_comparison_charts_writes_files(
    sample_experiment_records: list[ExperimentRecord],
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "charts"
    charts = generate_all_comparison_charts(sample_experiment_records, output_dir=out_dir)

    expected_keys = {
        "execution_time",
        "speedup",
        "efficiency",
        "scalability_dataset_size",
        "memory_consumption",
        "worker_utilization",
        "overhead_breakdown",
        "task_distribution",
    }
    assert expected_keys.issubset(charts.keys())

    for key in expected_keys:
        png_file = out_dir / f"{key}.png"
        assert png_file.exists()
        assert png_file.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_charts_handle_empty_records_gracefully() -> None:
    assert isinstance(plot_execution_time_comparison([]), Figure)
    assert isinstance(plot_speedup_comparison([]), Figure)
    assert isinstance(plot_efficiency_comparison([]), Figure)
    assert isinstance(plot_scalability([]), Figure)
    assert isinstance(plot_memory_comparison([]), Figure)
    assert isinstance(plot_worker_utilization([]), Figure)
    assert isinstance(plot_overhead_breakdown([]), Figure)
