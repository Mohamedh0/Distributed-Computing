"""Screen 2: Algorithm Selection."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any

from src.gui.registry import ALGORITHM_REGISTRY, AlgorithmSpec
from src.gui.theme import COLORS


class AlgorithmSelectionScreen(ttk.Frame):
    """Allows the user to inspect and select K-Means, Graph Processing, or Monte Carlo."""

    def __init__(self, parent: tk.Misc, app: Any) -> None:
        super().__init__(parent, style="Content.TFrame", padding=20)
        self.app = app
        self._selected_key = tk.StringVar(value="kmeans")
        self._build_ui()

    def _build_ui(self) -> None:
        ttk.Label(self, text="Select Computational Algorithm", style="Title.TLabel").pack(
            anchor="w"
        )
        ttk.Label(
            self,
            text="Choose one of the three distributed computing problems to configure and benchmark.",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 16))

        cards_container = ttk.Frame(self, style="Content.TFrame")
        cards_container.pack(fill="both", expand=True)

        for idx, spec in enumerate(ALGORITHM_REGISTRY.values()):
            self._build_algorithm_card(cards_container, spec, idx)

    def _build_algorithm_card(
        self, parent: ttk.Frame, spec: AlgorithmSpec, row_idx: int
    ) -> None:
        card = tk.Frame(
            parent,
            bg=COLORS["card_bg"],
            highlightbackground=COLORS["card_border"],
            highlightthickness=1,
            padx=18,
            pady=14,
        )
        card.pack(fill="x", pady=(0 if row_idx == 0 else 12, 0))

        header = ttk.Frame(card, style="Card.TFrame")
        header.pack(fill="x")
        ttk.Label(header, text=spec.short_title, style="CardTitle.TLabel").pack(side="left")
        ttk.Button(
            header,
            text="Select & Configure →",
            style="Accent.TButton",
            command=lambda k=spec.key: self._select_and_proceed(k),
        ).pack(side="right")

        desc_lbl = ttk.Label(
            card,
            text=spec.description,
            style="CardBody.TLabel",
            wraplength=860,
            justify="left",
        )
        desc_lbl.pack(anchor="w", pady=(8, 8))

        ops_frame = ttk.Frame(card, style="Card.TFrame")
        ops_frame.pack(fill="x")
        for op in spec.operations:
            ttk.Label(ops_frame, text=f"✓ {op}", style="CardBody.TLabel").pack(anchor="w")

    def _select_and_proceed(self, algorithm_key: str) -> None:
        self._selected_key.set(algorithm_key)
        self.app.select_algorithm(algorithm_key)
        self.app.show_screen("config")

    def refresh(self) -> None:
        pass
