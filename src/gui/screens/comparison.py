"""Screen 5: Performance Comparison (Interactive Matplotlib Charts)."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from src.gui.theme import COLORS
from src.models import ExecutionMode, ExperimentRecord
from src.visualization.comparison_charts import (
    plot_efficiency_comparison,
    plot_execution_time_comparison,
    plot_memory_comparison,
    plot_overhead_breakdown,
    plot_scalability,
    plot_speedup_comparison,
    plot_task_distribution,
    plot_worker_utilization,
)

CHART_OPTIONS: list[tuple[str, str]] = [
    ("execution_time", "1. Execution Time Comparison"),
    ("speedup", "2. Speedup Comparison"),
    ("efficiency", "3. Parallel Efficiency (%)"),
    ("scalability_size", "4. Scalability vs Dataset Size"),
    ("scalability_workers", "5. Scalability vs Workers"),
    ("memory", "6. Memory Consumption (Avg vs Peak RAM)"),
    ("worker_util", "7. Worker Utilization (%)"),
    ("overhead", "8. Compute vs Communication Overhead"),
    ("task_dist", "9. Task Distribution per Worker"),
]


class PerformanceComparisonScreen(ttk.Frame):
    """Displays interactive comparison charts for Sequential, Multi-Core, and Distributed runs."""

    def __init__(self, parent: tk.Misc, app: Any) -> None:
        super().__init__(parent, style="Content.TFrame", padding=20)
        self.app = app
        self._records: list[ExperimentRecord] = []
        self._current_fig: Figure | None = None
        self._canvas: FigureCanvasTkAgg | None = None
        self._toolbar: NavigationToolbar2Tk | None = None

        self.chart_var = tk.StringVar(value=CHART_OPTIONS[0][1])
        self.algo_filter_var = tk.StringVar(value="All Algorithms")
        self._build_ui()

    def _build_ui(self) -> None:
        header = ttk.Frame(self, style="Content.TFrame")
        header.pack(fill="x", pady=(0, 10))
        ttk.Label(header, text="Performance Comparison Charts", style="Title.TLabel").pack(
            side="left"
        )
        ttk.Button(
            header,
            text="Save Chart PNG",
            style="Accent.TButton",
            command=self._save_current_chart,
        ).pack(side="right")

        # Controls bar
        ctrl = tk.Frame(
            self,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["card_border"],
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        ctrl.pack(fill="x", pady=(0, 10))

        ttk.Label(ctrl, text="Chart:", style="CardBody.TLabel").pack(side="left")
        self.chart_combo = ttk.Combobox(
            ctrl,
            textvariable=self.chart_var,
            values=[label for _, label in CHART_OPTIONS],
            state="readonly",
            width=36,
        )
        self.chart_combo.pack(side="left", padx=(6, 16))
        self.chart_combo.bind("<<ComboboxSelected>>", lambda _e: self._render_chart())

        ttk.Label(ctrl, text="Filter Algorithm:", style="CardBody.TLabel").pack(side="left")
        self.filter_combo = ttk.Combobox(
            ctrl,
            textvariable=self.algo_filter_var,
            values=["All Algorithms"],
            state="readonly",
            width=26,
        )
        self.filter_combo.pack(side="left", padx=(6, 12))
        self.filter_combo.bind("<<ComboboxSelected>>", lambda _e: self._reload_from_store())

        ttk.Button(ctrl, text="Reload All History", command=self.refresh).pack(side="left")

        # Canvas container
        self.chart_frame = tk.Frame(
            self,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["card_border"],
            highlightthickness=1,
        )
        self.chart_frame.pack(fill="both", expand=True)

    def set_records(self, records: list[ExperimentRecord]) -> None:
        """Display charts for a specific selection of experiment records."""
        self._records = list(records)
        self._render_chart()

    def refresh(self) -> None:
        """Reload all stored records and update filter dropdown."""
        all_records = self.app.history_store.list_all()
        algos = sorted({r.config.algorithm for r in all_records})
        self.filter_combo.configure(values=["All Algorithms", *algos])
        self._reload_from_store()

    def _reload_from_store(self) -> None:
        selected = self.algo_filter_var.get()
        if selected == "All Algorithms":
            self._records = self.app.history_store.list_all()
        else:
            self._records = self.app.history_store.list_all(algorithm=selected)
        self._render_chart()

    def _build_figure(self) -> Figure:
        label_to_key = {label: key for key, label in CHART_OPTIONS}
        key = label_to_key.get(self.chart_var.get(), "execution_time")
        recs = self._records

        if key == "execution_time":
            return plot_execution_time_comparison(recs)
        if key == "speedup":
            return plot_speedup_comparison(recs)
        if key == "efficiency":
            return plot_efficiency_comparison(recs)
        if key == "scalability_size":
            return plot_scalability(recs, x_axis="dataset_size")
        if key == "scalability_workers":
            return plot_scalability(recs, x_axis="n_workers")
        if key == "memory":
            return plot_memory_comparison(recs)
        if key == "worker_util":
            return plot_worker_utilization(recs)
        if key == "overhead":
            return plot_overhead_breakdown(recs)

        parallel = [r for r in recs if r.config.mode != ExecutionMode.SEQUENTIAL and r.metrics.worker_stats]
        target = parallel[0] if parallel else (recs[0] if recs else None)
        if target is not None:
            return plot_task_distribution(target)
        return plot_execution_time_comparison([])

    def _render_chart(self) -> None:
        for child in self.chart_frame.winfo_children():
            child.destroy()

        fig = self._build_figure()
        self._current_fig = fig
        self._canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        self._canvas.draw()
        self._toolbar = NavigationToolbar2Tk(self._canvas, self.chart_frame, pack_toolbar=False)
        self._toolbar.update()
        self._toolbar.pack(side="bottom", fill="x")
        self._canvas.get_tk_widget().pack(fill="both", expand=True)

    def _save_current_chart(self) -> None:
        if self._current_fig is None:
            return
        path = filedialog.asksaveasfilename(
            title="Save Chart as PNG",
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png")],
        )
        if path:
            self._current_fig.savefig(path, dpi=150, bbox_inches="tight")
            messagebox.showinfo("Saved", f"Chart exported to:\n{path}")
