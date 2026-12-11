"""Main Desktop Application Window coordinating all 6 screens."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from src.gui.screens.algorithm_select import AlgorithmSelectionScreen
from src.gui.screens.comparison import PerformanceComparisonScreen
from src.gui.screens.config import ExperimentConfigScreen
from src.gui.screens.dashboard import DashboardScreen
from src.gui.screens.history import ExperimentHistoryScreen
from src.gui.screens.monitoring import ExecutionMonitoringScreen
from src.gui.theme import COLORS, apply_theme
from src.history.store import ExperimentHistoryStore
from src.models import ExperimentConfig, ExperimentRecord

NAV_ITEMS: list[tuple[str, str]] = [
    ("dashboard", "1. Dashboard"),
    ("algorithms", "2. Algorithms"),
    ("config", "3. Configuration"),
    ("monitoring", "4. Live Monitor"),
    ("comparison", "5. Performance Charts"),
    ("history", "6. Experiment History"),
]


class DistributedComputingApp:
    """Professional 6-screen desktop application for distributed computing benchmarks."""

    def __init__(self, db_path: str = "data/experiments.db") -> None:
        self.root = tk.Tk()
        self.root.title("Distributed Computing Benchmark Studio")
        self.root.geometry("1240x780")
        self.root.minsize(1024, 680)
        apply_theme(self.root)

        self.history_store = ExperimentHistoryStore(db_path=db_path)
        self._nav_buttons: dict[str, tk.Button] = {}
        self._screens: dict[str, ttk.Frame] = {}

        self._build_layout()
        self.show_screen("dashboard")

    def _build_layout(self) -> None:
        container = tk.Frame(self.root, bg=COLORS["content_bg"])
        container.pack(fill="both", expand=True)

        # Sidebar
        sidebar = tk.Frame(container, bg=COLORS["sidebar_bg"], width=225)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        brand = tk.Label(
            sidebar,
            text="Distributed\nComputing",
            bg=COLORS["sidebar_bg"],
            fg="#FFFFFF",
            font=("Segoe UI", 15, "bold"),
            justify="left",
            padx=18,
            pady=20,
        )
        brand.pack(anchor="w")

        for key, label in NAV_ITEMS:
            btn = tk.Button(
                sidebar,
                text=label,
                bg=COLORS["sidebar_bg"],
                fg=COLORS["sidebar_text"],
                activebackground=COLORS["sidebar_hover"],
                activeforeground="#FFFFFF",
                relief="flat",
                anchor="w",
                padx=18,
                pady=11,
                font=("Segoe UI", 10),
                cursor="hand2",
                command=lambda k=key: self.show_screen(k),
            )
            btn.pack(fill="x")
            self._nav_buttons[key] = btn

        # Content area holding stacked screens
        self.content = tk.Frame(container, bg=COLORS["content_bg"])
        self.content.pack(side="left", fill="both", expand=True)

        self._screens = {
            "dashboard": DashboardScreen(self.content, self),
            "algorithms": AlgorithmSelectionScreen(self.content, self),
            "config": ExperimentConfigScreen(self.content, self),
            "monitoring": ExecutionMonitoringScreen(self.content, self),
            "comparison": PerformanceComparisonScreen(self.content, self),
            "history": ExperimentHistoryScreen(self.content, self),
        }
        for screen in self._screens.values():
            screen.place(relx=0, rely=0, relwidth=1, relheight=1)

    def show_screen(self, key: str) -> None:
        """Switch the active screen and refresh its data."""
        for nav_key, btn in self._nav_buttons.items():
            btn.configure(
                bg=COLORS["sidebar_active"] if nav_key == key else COLORS["sidebar_bg"],
                fg="#FFFFFF" if nav_key == key else COLORS["sidebar_text"],
            )
        screen = self._screens[key]
        if hasattr(screen, "refresh"):
            screen.refresh()
        screen.tkraise()

    def select_algorithm(self, algorithm_key: str) -> None:
        """Pre-select an algorithm on the Configuration screen."""
        config_screen = self._screens["config"]
        assert isinstance(config_screen, ExperimentConfigScreen)
        config_screen.set_algorithm(algorithm_key)

    def start_experiment(
        self, algorithm_key: str, config: ExperimentConfig, benchmark_all: bool
    ) -> None:
        """Switch to Live Monitoring and launch the experiment asynchronously."""
        self.show_screen("monitoring")
        mon_screen = self._screens["monitoring"]
        assert isinstance(mon_screen, ExecutionMonitoringScreen)
        mon_screen.start_run(algorithm_key, config, benchmark_all)

    def on_experiments_completed(self, records: list[ExperimentRecord]) -> None:
        """Update Comparison screen with the latest benchmark results."""
        comp_screen = self._screens["comparison"]
        assert isinstance(comp_screen, PerformanceComparisonScreen)
        comp_screen.set_records(records)

    def show_comparison_for_records(self, records: list[ExperimentRecord]) -> None:
        """Switch to Screen 5 and display charts for the selected records."""
        comp_screen = self._screens["comparison"]
        assert isinstance(comp_screen, PerformanceComparisonScreen)
        self.show_screen("comparison")
        comp_screen.set_records(records)

    def run(self) -> None:
        """Start the Tkinter event loop."""
        self.root.mainloop()


def launch_gui(db_path: str = "data/experiments.db") -> None:
    """Launch the Distributed Computing Benchmark Studio desktop GUI."""
    app = DistributedComputingApp(db_path=db_path)
    app.run()
