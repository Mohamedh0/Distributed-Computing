"""Screen 6: Experiment History, Comparison, CSV Export & PDF Report Generation."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

from src.gui.theme import COLORS
from src.history.exporters import export_to_csv, export_to_pdf_report
from src.models import ExperimentRecord


class ExperimentHistoryScreen(ttk.Frame):
    """Browse, filter, compare, delete, and export past experiments to CSV/PDF."""

    def __init__(self, parent: tk.Misc, app: Any) -> None:
        super().__init__(parent, style="Content.TFrame", padding=20)
        self.app = app
        self._records_by_id: dict[str, ExperimentRecord] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        header = ttk.Frame(self, style="Content.TFrame")
        header.pack(fill="x", pady=(0, 12))
        ttk.Label(header, text="Experiment History & Reports", style="Title.TLabel").pack(
            side="left"
        )

        # Action toolbar
        bar = ttk.Frame(self, style="Content.TFrame")
        bar.pack(fill="x", pady=(0, 10))

        ttk.Button(
            bar,
            text="Compare Selected in Charts",
            style="Accent.TButton",
            command=self._compare_selected,
        ).pack(side="left", padx=(0, 8))
        ttk.Button(bar, text="Export CSV", command=self._export_csv).pack(side="left", padx=(0, 8))
        ttk.Button(bar, text="Generate PDF Report", command=self._export_pdf).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(bar, text="Refresh", command=self.refresh).pack(side="left", padx=(0, 8))
        ttk.Button(
            bar,
            text="Delete Selected",
            style="Danger.TButton",
            command=self._delete_selected,
        ).pack(side="right")

        # History table card
        table_card = tk.Frame(
            self,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["card_border"],
            highlightthickness=1,
            padx=10,
            pady=10,
        )
        table_card.pack(fill="both", expand=True)

        cols = (
            "id",
            "timestamp",
            "algorithm",
            "mode",
            "size",
            "workers",
            "chunk",
            "sched",
            "time",
            "speedup",
            "eff",
            "ram",
            "tasks",
        )
        self.tree = ttk.Treeview(
            table_card, columns=cols, show="headings", selectmode="extended"
        )
        col_defs = [
            ("id", "ID", 85),
            ("timestamp", "Timestamp", 140),
            ("algorithm", "Algorithm", 160),
            ("mode", "Mode", 105),
            ("size", "Size", 80),
            ("workers", "Workers", 60),
            ("chunk", "Chunk", 70),
            ("sched", "Sched", 65),
            ("time", "Time (s)", 75),
            ("speedup", "Speedup", 70),
            ("eff", "Eff (%)", 65),
            ("ram", "Peak RAM", 80),
            ("tasks", "OK/Fail", 70),
        ]
        for col, text, width in col_defs:
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor="center")

        yscroll = ttk.Scrollbar(table_card, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=yscroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        yscroll.pack(side="right", fill="y")

    def refresh(self) -> None:
        """Reload all saved experiments from SQLite."""
        for item in self.tree.get_children():
            self.tree.delete(item)

        records = self.app.history_store.list_all()
        self._records_by_id = {r.experiment_id: r for r in records}

        for rec in records:
            sp = f"{rec.metrics.speedup:.2f}x" if rec.metrics.speedup is not None else "-"
            eff = (
                f"{rec.metrics.efficiency * 100:.1f}%"
                if rec.metrics.efficiency is not None
                else "-"
            )
            self.tree.insert(
                "",
                "end",
                iid=rec.experiment_id,
                values=(
                    rec.experiment_id,
                    rec.timestamp,
                    rec.config.algorithm,
                    rec.config.mode.display_name,
                    f"{rec.config.dataset_size:,}",
                    rec.metrics.n_workers,
                    f"{rec.config.chunk_size:,}",
                    rec.config.scheduling.value,
                    f"{rec.metrics.execution_time_sec:.4f}",
                    sp,
                    eff,
                    f"{rec.metrics.peak_memory_mb:.1f} MB",
                    f"{rec.metrics.completed_tasks}/{rec.metrics.failed_tasks}",
                ),
            )

    def _selected_or_all_records(self) -> list[ExperimentRecord]:
        selected_ids = list(self.tree.selection())
        if selected_ids:
            return [self._records_by_id[eid] for eid in selected_ids if eid in self._records_by_id]
        return list(self._records_by_id.values())

    def _compare_selected(self) -> None:
        records = self._selected_or_all_records()
        if not records:
            messagebox.showinfo("No Data", "No experiments available to compare.")
            return
        self.app.show_comparison_for_records(records)

    def _export_csv(self) -> None:
        records = self._selected_or_all_records()
        if not records:
            messagebox.showinfo("No Data", "No experiments to export.")
            return
        path = filedialog.asksaveasfilename(
            title="Export Experiments to CSV",
            defaultextension=".csv",
            filetypes=[("CSV File", "*.csv")],
        )
        if path:
            export_to_csv(records, path)
            messagebox.showinfo("CSV Exported", f"Exported {len(records)} records to:\n{path}")

    def _export_pdf(self) -> None:
        records = self._selected_or_all_records()
        if not records:
            messagebox.showinfo("No Data", "No experiments to include in the PDF report.")
            return
        path = filedialog.asksaveasfilename(
            title="Generate PDF Performance Report",
            defaultextension=".pdf",
            filetypes=[("PDF Report", "*.pdf")],
        )
        if path:
            export_to_pdf_report(records, path, include_charts=True)
            messagebox.showinfo("PDF Generated", f"Performance report saved to:\n{path}")

    def _delete_selected(self) -> None:
        selected_ids = list(self.tree.selection())
        if not selected_ids:
            messagebox.showinfo("Select Rows", "Select one or more experiments to delete.")
            return
        if not messagebox.askyesno(
            "Confirm Delete", f"Delete {len(selected_ids)} selected experiment(s)?"
        ):
            return
        for eid in selected_ids:
            self.app.history_store.delete(eid)
        self.refresh()
