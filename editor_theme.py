"""Bảng màu và bảng điều khiển dùng chung."""

import tkinter as tk
from tkinter import ttk

BG = "#101820"
PANEL = "#192631"
FIELD = "#243542"
VIEW = "#0a1118"
TEXT = "#eff5f8"
MUTED = "#bacbd4"
ACCENT = "#82edcc"
LINE = "#385063"


def install_theme(root):
    root.configure(bg=BG)
    root.option_add("*TCombobox*Listbox.background", FIELD)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", "#34516c")
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=BG, foreground=TEXT, font=("Segoe UI", 10))
    style.configure("TFrame", background=BG)
    style.configure("Panel.TFrame", background=PANEL)
    style.configure("TLabel", background=BG, foreground=TEXT)
    style.configure("Panel.TLabel", background=PANEL)
    style.configure("Title.TLabel", font=("Segoe UI", 22, "bold"), foreground=TEXT)
    style.configure("Section.TLabel", font=("Segoe UI", 11, "bold"), background=PANEL)
    style.configure("Pane.TLabel", font=("Segoe UI", 11, "bold"), background=PANEL, padding=(12, 8))
    style.configure("Muted.TLabel", foreground=MUTED)
    style.configure("Hint.TLabel", foreground=MUTED, background=PANEL)
    style.configure("Notice.TLabel", foreground=ACCENT, background=PANEL)
    style.configure("TButton", background=FIELD, foreground=TEXT, bordercolor=LINE,
                    lightcolor=FIELD, darkcolor=FIELD, focuscolor=ACCENT, padding=(10, 6))
    style.map("TButton", background=[("disabled", BG), ("pressed", "#39536b"), ("active", "#30445a")],
              foreground=[("disabled", MUTED)])
    style.configure("Toolbar.TButton", padding=(12, 8), font=("Segoe UI", 10, "bold"))
    style.configure("Tab.TButton", padding=(15, 7), background=BG, foreground=MUTED)
    style.configure("Selected.Tab.TButton", background="#234b47", foreground=ACCENT,
                    bordercolor="#508477", lightcolor="#234b47", darkcolor="#234b47",
                    font=("Segoe UI", 10, "bold"))
    style.configure("Accent.TButton", background=ACCENT, foreground="#10251e", bordercolor=ACCENT,
                    font=("Segoe UI", 10, "bold"), lightcolor=ACCENT, darkcolor=ACCENT, padding=(12, 7))
    style.map("Accent.TButton", background=[("pressed", "#53c8a7"), ("active", "#8cf3d6")],
              foreground=[("!disabled", "#10251e")])
    style.configure("TCheckbutton", background=PANEL, foreground=TEXT, indicatorbackground=FIELD,
                    indicatorforeground="#152c23", padding=(0, 4))
    style.map("TCheckbutton", background=[("active", PANEL)], indicatorbackground=[("selected", ACCENT)])
    style.configure("Canvas.TCheckbutton", background=BG)
    style.map("Canvas.TCheckbutton", background=[("active", BG)])
    for widget in ("TEntry", "TSpinbox", "TCombobox"):
        style.configure(widget, fieldbackground=FIELD, foreground=TEXT, insertcolor=TEXT,
                        bordercolor=LINE, lightcolor=LINE, darkcolor=LINE, arrowcolor=TEXT,
                        background=FIELD, padding=(6, 4))
        style.map(widget, fieldbackground=[("readonly", FIELD)], foreground=[("readonly", TEXT)],
                  bordercolor=[("focus", ACCENT)])
    style.configure("Vertical.TScrollbar", background=FIELD, troughcolor=BG, bordercolor=BG,
                    arrowcolor=MUTED, lightcolor=FIELD, darkcolor=FIELD)


def card(parent, title):
    group = ttk.Frame(parent, style="Panel.TFrame", padding=10)
    group.pack(fill="x", pady=(0, 8))
    ttk.Label(group, text=title, style="Section.TLabel").pack(anchor="w", pady=(0, 6))
    return group


def scroll_panel(parent):
    outer = ttk.Frame(parent)
    outer.pack(fill="both", expand=True)
    canvas = tk.Canvas(outer, width=326, highlightthickness=0, background=BG)
    scrollbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    panel = ttk.Frame(canvas)
    window = canvas.create_window((0, 0), window=panel, anchor="nw")
    canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width - 2))
    panel.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
    return canvas, panel
