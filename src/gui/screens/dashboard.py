"""Screen 1: Main Dashboard."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any

from src.gui.registry import ALGORITHM_REGISTRY
from src.gui.theme import COLORS
from src.models import ExecutionMode
from src.monitoring.monitor import get_system_info


class DashboardScreen(ttk.Frame):
    """Displays application overview, hardware specs, modes, and recent experiments."""

    def __init__(self, parent: tk.Misc, app: Any) -> None:
        super().__init__(parent, style="Content.TFrame", padding=20)
        self.app = app
        self._build_ui()

    def _build_ui(self) -> None:
        # Header
        header = ttk.Frame(self, style="Content.TFrame")
        header.pack(fill="x", pady=(0, 14))
        ttk.Label(
            header,
            text="Distributed Computing Benchmark Studio",
            style="Title.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            header,
            text=(
                "Compare Sequential, Multi-Core (multiprocessing), and Dask Distributed "
                "execution across K-Means, Graph Processing, and Monte Carlo Simulation."
            ),
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        # System Info & Overview KPI cards
        sys_info = get_system_info()
        cards_row = ttk.Frame(self, style="Content.TFrame")
        cards_row.pack(fill="x", pady=(0, 14))

        self._total_runs_var = tk.StringVar(value="0")
        kpis = [
            ("CPU Cores", f"{sys_info.logical_cores} ({sys_info.physical_cores} physical)"),
            ("System Memory", f"{sys_info.total_memory_gb:.1f} GB ({sys_info.available_memory_gb:.1f} GB free)"),
            ("Available Algorithms", str(len(ALGORITHM_REGISTRY))),
            ("Execution Modes", "3 (Seq / MP / Dask)"),
        ]
        for idx, (label, val) in enumerate(kpis):
            card = tk.Frame(
                cards_row,
                bg=COLORS["card_bg"],
                highlightbackground=COLORS["card_border"],
                highlightthickness=1,
                padx=14,
                pady=12,
            )
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 8, 0))
            cards_row.columnconfigure(idx, weight=1)
            ttk.Label(card, text=label, style="CardBody.TLabel").pack(anchor="w")
            ttk.Label(card, text=val, style="CardTitle.TLabel").pack(anchor="w", pady=(4, 0))

        # Algorithms & Execution Modes overview row
        info_row = ttk.Frame(self, style="Content.TFrame")
        info_row.pack(fill="x", pady=(0, 14))
        info_row.columnconfigure(0, weight=1)
        info_row.columnconfigure(1, weight=1)

        alg_card = tk.Frame(
            info_row,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["card_border"],
            highlightthickness=1,
            padx=14,
            pady=12,
        )
        alg_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        ttk.Label(alg_card, text="Available Algorithms", style="CardTitle.TLabel").pack(anchor="w")
        for spec in ALGORITHM_REGISTRY.values():
            ttk.Label(
                alg_card,
                text=f"• {spec.short_title}",
                style="CardBody.TLabel",
            ).pack(anchor="w", pady=(4, 0))

        mode_card = tk.Frame(
            info_row,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["card_border"],
            highlightthickness=1,
            padx=14,
            pady=12,
        )
        mode_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        ttk.Label(mode_card, text="Supported Execution Modes", style="CardTitle.TLabel").pack(
            anchor="w"
        )
        mode_descs = {
            ExecutionMode.SEQUENTIAL: "Single-process baseline execution",
            ExecutionMode.MULTICORE: "Parallel CPU execution via Python multiprocessing",
            ExecutionMode.DISTRIBUTED: "Clustered task execution via Dask Distributed",
        }
        for mode, desc in mode_descs.items():
            ttk.Label(
                mode_card,
                text=f"• {mode.display_name}: {desc}",
                style="CardBody.TLabel",
            ).pack(anchor="w", pady=(4, 0))

        # Recent Experiments table
        recent_card = tk.Frame(
            self,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["card_border"],
            highlightthickness=1,
            padx=14,
            pady=12,
        )
        recent_card.pack(fill="both", expand=True)

        top_bar = ttk.Frame(recent_card, style="Card.TFrame")
        top_bar.pack(fill="x", pady=(0, 8))
        ttk.Label(top_bar, text="Recent Experiments", style="CardTitle.TLabel").pack(side="left")
        ttk.Button(
            top_bar,
            text="New Experiment →",
            style="Accent.TButton",
            command=lambda: self.app.show_screen("algorithms"),
        ).pack(side="right")

        cols = ("id", "timestamp", "algorithm", "mode", "size", "workers", "time", "speedup")
        self.tree = ttk.Treeview(recent_card, columns=cols, show="headings", height=8)
        headings = {
            "id": ("ID", 90),
            "timestamp": ("Timestamp", 150),
            "algorithm": ("Algorithm", 180),
            "mode": ("Mode", 110),
            "size": ("Dataset Size", 95),
            "workers": ("Workers", 70),
            "time": ("Time (s)", 85),
            "speedup": ("Speedup", 80),
        }
        for col, (text, width) in headings.items():
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor="center")

        self.tree.pack(fill="both", expand=True)

    def refresh(self) -> None:
        """Reload recent experiments from SQLite history."""
        for item in self.tree.get_children():
            self.tree.delete(item)

        records = self.app.history_store.list_all(limit=10)
        self._total_runs_var.set(str(self.app.history_store.count()))
        for rec in records:
            sp = f"{rec.metrics.speedup:.2f}x" if rec.metrics.speedup is not None else "-"
            self.tree.insert(
                "",
                "end",
                values=(
                    rec.experiment_id,
                    rec.timestamp,
                    rec.config.algorithm,
                    rec.config.mode.display_name,
                    f"{rec.config.dataset_size:,}",
                    rec.metrics.n_workers,
                    f"{rec.metrics.execution_time_sec:.4f}",
                    sp,
                ),
            )
