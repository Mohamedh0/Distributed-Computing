"""Results and Performance Comparison visualization engine."""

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

__all__ = [
    "figure_to_png_bytes",
    "generate_all_comparison_charts",
    "plot_execution_time_comparison",
    "plot_speedup_comparison",
    "plot_efficiency_comparison",
    "plot_scalability",
    "plot_memory_comparison",
    "plot_worker_utilization",
    "plot_task_distribution",
    "plot_overhead_breakdown",
]
