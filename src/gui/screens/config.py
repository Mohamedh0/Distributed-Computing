"""Screen 3: Experiment Configuration."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

from src.gui.registry import ALGORITHM_REGISTRY
from src.gui.theme import COLORS
from src.models import ExecutionMode, ExperimentConfig, SchedulingStrategy
from src.monitoring.monitor import get_system_info


class ExperimentConfigScreen(ttk.Frame):
    """Configures dataset, algorithm parameters, execution mode, workers, chunks, and fault tolerance."""

    def __init__(self, parent: tk.Misc, app: Any) -> None:
        super().__init__(parent, style="Content.TFrame", padding=20)
        self.app = app
        self._sys_cores = get_system_info().logical_cores

        # Shared config variables
        self.algo_key_var = tk.StringVar(value="kmeans")
        self.mode_var = tk.StringVar(value="benchmark_all")
        self.dataset_size_var = tk.StringVar(value="10000")
        self.dataset_path_var = tk.StringVar(value="")
        self.workers_var = tk.StringVar(value=str(min(4, self._sys_cores)))
        self.chunk_size_var = tk.StringVar(value="2500")
        self.scheduling_var = tk.StringVar(value=SchedulingStrategy.DYNAMIC.value)
        self.load_balancing_var = tk.BooleanVar(value=True)
        self.simulate_fault_var = tk.BooleanVar(value=False)
        self.repetitions_var = tk.StringVar(value="1")
        self.seed_var = tk.StringVar(value="42")

        # K-Means specific
        self.k_clusters_var = tk.StringVar(value="5")
        self.k_features_var = tk.StringVar(value="4")
        self.k_max_iter_var = tk.StringVar(value="50")
        self.k_tol_var = tk.StringVar(value="0.0001")
        self.k_init_var = tk.StringVar(value="kmeans++")

        # Graph specific
        self.g_operation_var = tk.StringVar(value="page_rank")
        self.g_edges_var = tk.StringVar(value="1500")

        # Monte Carlo specific
        self.mc_initial_val_var = tk.StringVar(value="100000.0")
        self.mc_confidence_var = tk.StringVar(value="0.95")

        self._build_ui()
        self.set_algorithm("kmeans")

    def _build_ui(self) -> None:
        ttk.Label(self, text="Experiment Configuration", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            self,
            text="Configure dataset size, algorithm parameters, parallel workers, chunk size, and fault tolerance.",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 12))

        grid_frame = ttk.Frame(self, style="Content.TFrame")
        grid_frame.pack(fill="both", expand=True)
        grid_frame.columnconfigure(0, weight=1)
        grid_frame.columnconfigure(1, weight=1)

        # Left Card: Algorithm & Dataset
        left_card = tk.Frame(
            grid_frame,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["card_border"],
            highlightthickness=1,
            padx=16,
            pady=14,
        )
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        ttk.Label(left_card, text="1. Algorithm & Dataset", style="CardTitle.TLabel").pack(
            anchor="w", pady=(0, 10)
        )

        self._add_combo_row(
            left_card,
            "Algorithm:",
            self.algo_key_var,
            list(ALGORITHM_REGISTRY.keys()),
            on_change=lambda _e: self.set_algorithm(self.algo_key_var.get()),
        )
        self._add_entry_row(left_card, "Dataset Size (points/nodes/sims):", self.dataset_size_var)

        # Upload dataset row
        upload_row = ttk.Frame(left_card, style="Card.TFrame")
        upload_row.pack(fill="x", pady=4)
        ttk.Label(upload_row, text="Dataset File (optional):", style="CardBody.TLabel", width=26).pack(
            side="left"
        )
        ttk.Entry(upload_row, textvariable=self.dataset_path_var).pack(
            side="left", fill="x", expand=True, padx=(0, 6)
        )
        ttk.Button(upload_row, text="Browse...", command=self._browse_dataset).pack(side="left")
        ttk.Button(
            upload_row,
            text="Clear",
            command=lambda: self.dataset_path_var.set(""),
        ).pack(side="left", padx=(4, 0))

        # Dynamic algorithm-specific parameter frame
        self.algo_params_frame = ttk.Frame(left_card, style="Card.TFrame")
        self.algo_params_frame.pack(fill="x", pady=(10, 0))

        # Right Card: Execution & Advanced Options
        right_card = tk.Frame(
            grid_frame,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["card_border"],
            highlightthickness=1,
            padx=16,
            pady=14,
        )
        right_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        ttk.Label(
            right_card, text="2. Execution & Advanced Settings", style="CardTitle.TLabel"
        ).pack(anchor="w", pady=(0, 10))

        self._add_combo_row(
            right_card,
            "Execution Mode:",
            self.mode_var,
            ["benchmark_all", "sequential", "multicore", "distributed"],
        )
        self._add_entry_row(right_card, f"Number of Workers (max {self._sys_cores}):", self.workers_var)
        self._add_combo_row(
            right_card,
            "Chunk Size:",
            self.chunk_size_var,
            ["100", "1000", "2500", "10000", "25000", "50000"],
            readonly=False,
        )
        self._add_combo_row(
            right_card,
            "Scheduling Strategy:",
            self.scheduling_var,
            [SchedulingStrategy.DYNAMIC.value, SchedulingStrategy.STATIC.value],
        )
        self._add_entry_row(right_card, "Repetitions:", self.repetitions_var)
        self._add_entry_row(right_card, "Random Seed:", self.seed_var)

        ttk.Checkbutton(
            right_card,
            text="Enable Load Balancing (balanced chunk partitioning)",
            variable=self.load_balancing_var,
        ).pack(anchor="w", pady=(8, 2))
        ttk.Checkbutton(
            right_card,
            text="Simulate Worker Failure (Fault Tolerance & Recovery Demo)",
            variable=self.simulate_fault_var,
        ).pack(anchor="w", pady=2)

        # Action Bar
        action_bar = ttk.Frame(self, style="Content.TFrame")
        action_bar.pack(fill="x", pady=(14, 0))
        ttk.Button(
            action_bar,
            text="▶ Start Experiment (Monitor Live)",
            style="Accent.TButton",
            command=self._launch_experiment,
        ).pack(side="right")

    def _add_entry_row(self, parent: tk.Misc, label: str, var: tk.StringVar) -> None:
        row = ttk.Frame(parent, style="Card.TFrame")
        row.pack(fill="x", pady=4)
        ttk.Label(row, text=label, style="CardBody.TLabel", width=26).pack(side="left")
        ttk.Entry(row, textvariable=var).pack(side="left", fill="x", expand=True)

    def _add_combo_row(
        self,
        parent: tk.Misc,
        label: str,
        var: tk.StringVar,
        values: list[str],
        readonly: bool = True,
        on_change: Any = None,
    ) -> None:
        row = ttk.Frame(parent, style="Card.TFrame")
        row.pack(fill="x", pady=4)
        ttk.Label(row, text=label, style="CardBody.TLabel", width=26).pack(side="left")
        combo = ttk.Combobox(
            row,
            textvariable=var,
            values=values,
            state="readonly" if readonly else "normal",
        )
        combo.pack(side="left", fill="x", expand=True)
        if on_change is not None:
            combo.bind("<<ComboboxSelected>>", on_change)

    def _browse_dataset(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Dataset File",
            filetypes=[("CSV / NumPy files", "*.csv *.npy"), ("All files", "*.*")],
        )
        if path:
            self.dataset_path_var.set(path)

    def set_algorithm(self, key: str) -> None:
        """Update dynamic algorithm-specific parameter fields."""
        if key not in ALGORITHM_REGISTRY:
            return
        spec = ALGORITHM_REGISTRY[key]
        self.algo_key_var.set(key)
        self.dataset_size_var.set(str(spec.default_dataset_size))
        self.chunk_size_var.set(str(spec.default_chunk_size))

        for child in self.algo_params_frame.winfo_children():
            child.destroy()

        ttk.Label(
            self.algo_params_frame,
            text=f"{spec.name} Parameters",
            style="CardTitle.TLabel",
        ).pack(anchor="w", pady=(0, 6))

        if key == "kmeans":
            self._add_entry_row(self.algo_params_frame, "Number of Clusters (K):", self.k_clusters_var)
            self._add_entry_row(self.algo_params_frame, "Number of Features:", self.k_features_var)
            self._add_entry_row(self.algo_params_frame, "Max Iterations:", self.k_max_iter_var)
            self._add_entry_row(self.algo_params_frame, "Convergence Tolerance:", self.k_tol_var)
            self._add_combo_row(
                self.algo_params_frame,
                "Initialization Method:",
                self.k_init_var,
                ["kmeans++", "random"],
            )
        elif key == "graph":
            self._add_combo_row(
                self.algo_params_frame,
                "Graph Operation:",
                self.g_operation_var,
                ["bfs", "shortest_path", "page_rank", "degree_centrality"],
            )
            self._add_entry_row(self.algo_params_frame, "Number of Edges:", self.g_edges_var)
        elif key == "monte_carlo":
            self._add_entry_row(
                self.algo_params_frame,
                "Initial Portfolio Value ($):",
                self.mc_initial_val_var,
            )
            self._add_entry_row(
                self.algo_params_frame,
                "VaR Confidence (0 < c < 1):",
                self.mc_confidence_var,
            )

    def build_config(self) -> tuple[str, ExperimentConfig, bool]:
        """Validate UI fields and build ``(algorithm_key, ExperimentConfig, benchmark_all)``."""
        key = self.algo_key_var.get()
        spec = ALGORITHM_REGISTRY[key]
        mode_str = self.mode_var.get()
        benchmark_all = mode_str == "benchmark_all"
        mode = ExecutionMode.SEQUENTIAL if benchmark_all else ExecutionMode(mode_str)

        dataset_size = int(self.dataset_size_var.get())
        n_workers = int(self.workers_var.get())
        chunk_size = int(self.chunk_size_var.get())
        repetitions = int(self.repetitions_var.get())
        random_seed = int(self.seed_var.get())
        dataset_path = self.dataset_path_var.get().strip() or None

        if dataset_size <= 0 or n_workers <= 0 or chunk_size <= 0 or repetitions <= 0:
            raise ValueError("Dataset size, workers, chunk size, and repetitions must be positive.")

        algo_params: dict[str, Any] = {}
        if key == "kmeans":
            algo_params = {
                "n_clusters": int(self.k_clusters_var.get()),
                "n_features": int(self.k_features_var.get()),
                "max_iter": int(self.k_max_iter_var.get()),
                "tol": float(self.k_tol_var.get()),
                "init_method": self.k_init_var.get(),
            }
        elif key == "graph":
            algo_params = {
                "operation": self.g_operation_var.get(),
                "n_nodes": dataset_size,
                "n_edges": int(self.g_edges_var.get()),
            }
        elif key == "monte_carlo":
            algo_params = {
                "initial_value": float(self.mc_initial_val_var.get()),
                "confidence": float(self.mc_confidence_var.get()),
                "weights": (0.5, 0.3, 0.2),
                "mean_returns": (0.07, 0.04, 0.02),
                "volatility": (0.18, 0.10, 0.05),
            }

        config = ExperimentConfig(
            algorithm=spec.name,
            mode=mode,
            dataset_size=dataset_size,
            n_workers=n_workers,
            chunk_size=chunk_size,
            scheduling=SchedulingStrategy(self.scheduling_var.get()),
            load_balancing=bool(self.load_balancing_var.get()),
            simulate_fault=bool(self.simulate_fault_var.get()),
            repetitions=repetitions,
            random_seed=random_seed,
            dataset_path=dataset_path,
            algorithm_params=algo_params,
        )
        return key, config, benchmark_all

    def _launch_experiment(self) -> None:
        try:
            key, config, benchmark_all = self.build_config()
        except Exception as exc:
            messagebox.showerror("Invalid Configuration", str(exc))
            return

        self.app.start_experiment(key, config, benchmark_all)

    def refresh(self) -> None:
        pass
