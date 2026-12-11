"""Modern ttk visual theme and color palette for the desktop GUI."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

COLORS = {
    "sidebar_bg": "#0F172A",
    "sidebar_hover": "#1E293B",
    "sidebar_active": "#2563EB",
    "sidebar_text": "#E2E8F0",
    "sidebar_muted": "#94A3B8",
    "content_bg": "#F8FAFC",
    "card_bg": "#FFFFFF",
    "card_border": "#E2E8F0",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "accent": "#2563EB",
    "accent_hover": "#1D4ED8",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
}


def apply_theme(root: tk.Misc) -> ttk.Style:
    """Configure a crisp, modern ttk theme for the application."""
    style = ttk.Style(root)
    available = style.theme_names()
    if "clam" in available:
        style.theme_use("clam")

    style.configure("Content.TFrame", background=COLORS["content_bg"])
    style.configure("Card.TFrame", background=COLORS["card_bg"], relief="flat")
    style.configure("Sidebar.TFrame", background=COLORS["sidebar_bg"])

    style.configure(
        "Title.TLabel",
        background=COLORS["content_bg"],
        foreground=COLORS["text_primary"],
        font=("Segoe UI", 18, "bold"),
    )
    style.configure(
        "Subtitle.TLabel",
        background=COLORS["content_bg"],
        foreground=COLORS["text_secondary"],
        font=("Segoe UI", 10),
    )
    style.configure(
        "CardTitle.TLabel",
        background=COLORS["card_bg"],
        foreground=COLORS["text_primary"],
        font=("Segoe UI", 11, "bold"),
    )
    style.configure(
        "CardBody.TLabel",
        background=COLORS["card_bg"],
        foreground=COLORS["text_secondary"],
        font=("Segoe UI", 9),
    )
    style.configure(
        "MetricValue.TLabel",
        background=COLORS["card_bg"],
        foreground=COLORS["accent"],
        font=("Segoe UI", 18, "bold"),
    )
    style.configure(
        "Accent.TButton",
        background=COLORS["accent"],
        foreground="#FFFFFF",
        font=("Segoe UI", 10, "bold"),
        padding=(14, 7),
    )
    style.map(
        "Accent.TButton",
        background=[("active", COLORS["accent_hover"]), ("disabled", "#94A3B8")],
    )
    style.configure(
        "Danger.TButton",
        background=COLORS["danger"],
        foreground="#FFFFFF",
        font=("Segoe UI", 10, "bold"),
        padding=(14, 7),
    )
    style.map(
        "Danger.TButton",
        background=[("active", "#DC2626"), ("disabled", "#94A3B8")],
    )
    style.configure(
        "Treeview",
        background="#FFFFFF",
        fieldbackground="#FFFFFF",
        foreground=COLORS["text_primary"],
        rowheight=26,
        font=("Segoe UI", 9),
    )
    style.configure(
        "Treeview.Heading",
        background="#E2E8F0",
        foreground=COLORS["text_primary"],
        font=("Segoe UI", 9, "bold"),
    )
    return style
