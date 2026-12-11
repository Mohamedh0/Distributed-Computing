"""Screen 4: Live Execution Monitoring & Fault Tolerance Log."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

from src.gui.registry import get_algorithm_instance
from src.gui.theme import COLORS
from src.models import ExperimentConfig, ExperimentRecord, ProgressUpdate


class ExecutionMonitoringScreen(ttk.Frame):
    """Runs experiments asynchronously while keeping the GUI responsive."""

    def __init__(self, parent: tk.Misc, app: Any) -> None:
        super().__init__(parent, style="Content.TFrame", padding=20)
        self.app = app
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._cancel_event: threading.Event | None = None
        self._worker_thread: threading.Thread | None = None
        self._is_running = False
        self._build_ui()

    def _build_ui(self) -> None:
        header = ttk.Frame(self, style="Content.TFrame")
        header.pack(fill="x", pady=(0, 12))
        ttk.Label(header, text="Live Execution Monitoring", style="Title.TLabel").pack(side="left")

        btn_box = ttk.Frame(header, style="Content.TFrame")
        btn_box.pack(side="right")
        self.stop_btn = ttk.Button(
            btn_box,
            text="■ Stop Experiment",
            style="Danger.TButton",
            command=self.stop_experiment,
            state="disabled",
        )
        self.stop_btn.pack(side="left", padx=(0, 8))
        self.compare_btn = ttk.Button(
            btn_box,
            text="View Comparison Charts →",
            style="Accent.TButton",
            command=lambda: self.app.show_screen("comparison"),
        )
        self.compare_btn.pack(side="left")

        # Progress bar card
        prog_card = tk.Frame(
            self,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["card_border"],
            highlightthickness=1,
            padx=16,
            pady=12,
        )
        prog_card.pack(fill="x", pady=(0, 12))

        self.status_var = tk.StringVar(value="Idle — configure an experiment to start.")
        ttk.Label(prog_card, textvariable=self.status_var, style="CardTitle.TLabel").pack(
            anchor="w"
        )
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(
            prog_card, variable=self.progress_var, maximum=100.0, mode="determinate"
        )
        self.progress_bar.pack(fill="x", pady=(8, 0))

        # Live metric tiles
        metrics_row = ttk.Frame(self, style="Content.TFrame")
        metrics_row.pack(fill="x", pady=(0, 12))

        self.metric_vars: dict[str, tk.StringVar] = {
            "mode": tk.StringVar(value="-"),
            "workers": tk.StringVar(value="0"),
            "completed": tk.StringVar(value="0"),
            "failed": tk.StringVar(value="0 (0 recovered)"),
            "cpu": tk.StringVar(value="0.0%"),
            "ram": tk.StringVar(value="0.0 MB"),
            "elapsed": tk.StringVar(value="0.00s"),
        }
        tiles = [
            ("Execution Mode", "mode"),
            ("Active Workers", "workers"),
            ("Completed Tasks", "completed"),
            ("Failed / Recovered", "failed"),
            ("CPU Usage", "cpu"),
            ("RAM Usage", "ram"),
            ("Elapsed Time", "elapsed"),
        ]
        for idx, (label, key) in enumerate(tiles):
            tile = tk.Frame(
                metrics_row,
                bg=COLORS["card_bg"],
                highlightbackground=COLORS["card_border"],
                highlightthickness=1,
                padx=10,
                pady=10,
            )
            tile.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0))
            metrics_row.columnconfigure(idx, weight=1)
            ttk.Label(tile, text=label, style="CardBody.TLabel").pack(anchor="w")
            ttk.Label(tile, textvariable=self.metric_vars[key], style="CardTitle.TLabel").pack(
                anchor="w", pady=(4, 0)
            )

        # Lower split: Worker Status Table + Execution / Fault Tolerance Log
        lower = ttk.Frame(self, style="Content.TFrame")
        lower.pack(fill="both", expand=True)
        lower.columnconfigure(0, weight=1)
        lower.columnconfigure(1, weight=1)
        lower.rowconfigure(0, weight=1)

        worker_card = tk.Frame(
            lower,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["card_border"],
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        worker_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        ttk.Label(worker_card, text="Worker Status", style="CardTitle.TLabel").pack(
            anchor="w", pady=(0, 6)
        )

        w_cols = ("worker_id", "tasks", "failed", "time", "items")
        self.worker_tree = ttk.Treeview(worker_card, columns=w_cols, show="headings")
        for col, text, width in [
            ("worker_id", "Worker ID", 150),
            ("tasks", "Completed", 75),
            ("failed", "Failed", 55),
            ("time", "Task Time (s)", 90),
            ("items", "Items", 80),
        ]:
            self.worker_tree.heading(col, text=text)
            self.worker_tree.column(col, width=width, anchor="center")
        self.worker_tree.pack(fill="both", expand=True)

        log_card = tk.Frame(
            lower,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["card_border"],
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        log_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        ttk.Label(
            log_card, text="Execution, Results & Fault Recovery Log", style="CardTitle.TLabel"
        ).pack(anchor="w", pady=(0, 6))

        self.log_text = tk.Text(
            log_card,
            wrap="word",
            font=("Consolas", 9),
            bg="#0F172A",
            fg="#E2E8F0",
            relief="flat",
            padx=8,
            pady=8,
        )
        self.log_text.pack(fill="both", expand=True)

    def _append_log(self, msg: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def start_run(
        self, algorithm_key: str, config: ExperimentConfig, benchmark_all: bool
    ) -> None:
        """Launch an experiment in a background thread."""
        if self._is_running:
            messagebox.showwarning("Experiment Running", "An experiment is already running.")
            return

        self._is_running = True
        self._cancel_event = threading.Event()
        self.stop_btn.configure(state="normal")
        self.progress_var.set(0.0)
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
        for item in self.worker_tree.get_children():
            self.worker_tree.delete(item)

        mode_label = "All 3 Modes (Benchmark)" if benchmark_all else config.mode.display_name
        self.status_var.set(f"Running {config.algorithm} — {mode_label}...")
        self._append_log(
            f"[START] {config.algorithm} | mode={mode_label} | size={config.dataset_size:,} "
            f"| workers={config.n_workers} | chunk={config.chunk_size:,} "
            f"| scheduling={config.scheduling.value} | fault_sim={config.simulate_fault}"
        )

        def _worker() -> None:
            try:
                algo = get_algorithm_instance(algorithm_key)

                def _cb(update: ProgressUpdate) -> None:
                    self._queue.put(("progress", update))

                if benchmark_all:
                    records = algo.benchmark_all_modes(
                        base_config=config,
                        progress_callback=_cb,
                        cancel_event=self._cancel_event,
                        history_store=self.app.history_store,
                    )
                else:
                    _, rec = algo.run_experiment(
                        config=config,
                        progress_callback=_cb,
                        cancel_event=self._cancel_event,
                    )
                    self.app.history_store.save(rec)
                    records = [rec]

                self._queue.put(("done", records))
            except Exception as exc:
                self._queue.put(("error", str(exc)))

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()
        self.after(100, self._poll_queue)

    def stop_experiment(self) -> None:
        """Signal cooperative cancellation to the running experiment."""
        if self._cancel_event is not None:
            self._cancel_event.set()
            self._append_log("[STOP] Cancellation requested by user...")
            self.status_var.set("Stopping experiment...")

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "progress":
                    self._handle_progress(payload)
                elif kind == "done":
                    self._handle_done(payload)
                    return
                elif kind == "error":
                    self._handle_error(payload)
                    return
        except queue.Empty:
            pass

        if self._is_running:
            self.after(100, self._poll_queue)

    def _handle_progress(self, update: ProgressUpdate) -> None:
        self.progress_var.set(update.progress_percent)
        self.status_var.set(update.status_message or f"Running {update.mode.display_name}...")
        self.metric_vars["mode"].set(update.mode.display_name)
        self.metric_vars["workers"].set(str(update.active_workers))
        self.metric_vars["completed"].set(str(update.completed_tasks))
        self.metric_vars["failed"].set(f"{update.failed_tasks} ({update.recovered_tasks} rec)")
        self.metric_vars["cpu"].set(f"{update.cpu_percent:.1f}%")
        self.metric_vars["ram"].set(f"{update.memory_mb:.1f} MB")
        self.metric_vars["elapsed"].set(f"{update.elapsed_sec:.2f}s")

        for item in self.worker_tree.get_children():
            self.worker_tree.delete(item)
        for ws in update.worker_stats:
            self.worker_tree.insert(
                "",
                "end",
                values=(
                    ws.worker_id,
                    ws.tasks_completed,
                    ws.tasks_failed,
                    f"{ws.total_task_time_sec:.4f}",
                    f"{ws.items_processed:,}",
                ),
            )

        if update.fault_event is not None:
            fe = update.fault_event
            self._append_log(
                f"[FAULT RECOVERY] iter={fe.iteration} chunk={fe.chunk_index} "
                f"recovered={fe.recovered} ({fe.recovery_time_sec:.4f}s): {fe.reason}"
            )

    def _handle_done(self, records: list[ExperimentRecord]) -> None:
        self._is_running = False
        self.stop_btn.configure(state="disabled")
        self.progress_var.set(100.0)
        self.status_var.set(f"Completed {len(records)} run(s) and saved to Experiment History.")

        for rec in records:
            sp = f"{rec.metrics.speedup:.2f}x" if rec.metrics.speedup is not None else "N/A"
            eff = (
                f"{rec.metrics.efficiency * 100:.1f}%"
                if rec.metrics.efficiency is not None
                else "N/A"
            )
            self._append_log(
                f"[DONE] {rec.config.mode.display_name:18s} | time={rec.metrics.execution_time_sec:.4f}s "
                f"| speedup={sp} | eff={eff} | peak_ram={rec.metrics.peak_memory_mb:.1f}MB "
                f"| tasks={rec.metrics.completed_tasks} (failed={rec.metrics.failed_tasks})"
            )
            for fe in rec.metrics.fault_events:
                self._append_log(
                    f"       ↳ Fault recovered: iter={fe.iteration}, chunk={fe.chunk_index}, "
                    f"time={fe.recovery_time_sec:.4f}s"
                )

        self.app.on_experiments_completed(records)

    def _handle_error(self, error_msg: str) -> None:
        self._is_running = False
        self.stop_btn.configure(state="disabled")
        self.status_var.set("Experiment failed — see log.")
        self._append_log(f"[ERROR] {error_msg}")
        messagebox.showerror("Execution Error", error_msg)

    def refresh(self) -> None:
        pass
