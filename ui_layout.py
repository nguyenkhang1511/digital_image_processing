"""Bố cục cửa sổ chính."""
import tkinter as tk
from tkinter import ttk
from editor_theme import VIEW, LINE, PANEL, FIELD, ACCENT, card, scroll_panel


RESTORE_LEGEND = "Đỏ: vùng sửa  ·  Cam: xước  ·  Tím: bong  ·  Xanh: giữ  ·  Vàng: nguồn"

def build(app):
    self = app
    toolbar = ttk.Frame(self, padding=(16, 12), style="Panel.TFrame")
    toolbar.pack(fill="x")
    self.toolbar_buttons = []
    for column, (label, command) in enumerate((
        ("Mở ảnh", self.open_image), ("Lưu kết quả", self.save_result),
        ("Hoàn tác", self.undo), ("Về ảnh gốc", self.reset),
    )):
        toolbar.columnconfigure(column, weight=1, uniform="toolbar")
        button = ttk.Button(toolbar, text=label, command=command,
                            style="Accent.TButton" if column == 0 else "Toolbar.TButton")
        button.grid(row=0, column=column, sticky="nsew", padx=4)
        self.toolbar_buttons.append(button)

    bar = ttk.Frame(self, padding=(20, 10, 20, 10))
    bar.pack(fill="x")
    ttk.Label(bar, text="Xưởng Ảnh", style="Title.TLabel").pack(side="left", padx=(0, 20))
    self.mode_buttons = {}
    for key, label in (("restore", "Phục chế ảnh cũ"), ("object", "Xóa vật thể")):
        button = ttk.Button(bar, text=label, command=lambda mode=key: self.set_mode(mode),
                            style="Selected.Tab.TButton" if key == self.mode else "Tab.TButton")
        button.pack(side="left", padx=(0, 6))
        self.mode_buttons[key] = button
    ttk.Label(self, textvariable=self.status, padding=(20, 7), style="Muted.TLabel").pack(side="bottom", fill="x")
    body = ttk.Frame(self, padding=(20, 0, 20, 0))
    body.pack(fill="both", expand=True)
    controls = ttk.Frame(body)
    controls.pack(side="left", fill="y", padx=(0, 14))
    actions = ttk.Frame(controls, style="Panel.TFrame", padding=9)
    actions.pack(side="bottom", fill="x", pady=(6, 0))
    self.apply_button = ttk.Button(actions, text="Áp dụng phục chế", command=self.apply, style="Accent.TButton")
    self.apply_button.pack(fill="x")
    self.auto_button = ttk.Button(actions, text="Tự động phục chế", command=self.apply_automatic)
    self.auto_button.pack(fill="x", pady=(5, 0))
    self.notice_label = ttk.Label(actions, textvariable=self.tool_note, wraplength=293, style="Notice.TLabel")
    self.notice_label.pack(fill="x", pady=(6, 0))
    self.side_scroll, scroll_area = scroll_panel(controls)
    scroll_area.columnconfigure(0, weight=1)
    self.restore_panel = ttk.Frame(scroll_area)
    self.object_panel = ttk.Frame(scroll_area)
    self.restore_panel.grid(row=0, column=0, sticky="new")
    self.object_panel.grid(row=0, column=0, sticky="new")
    self.object_panel.grid_remove()
    build_removal(self)
    side = self.restore_panel
    tone = card(side, "Độ sáng và chi tiết")
    self.control(tone, "Gamma (<1 sáng hơn)", self.gamma, .45, 2.0, .05, editable=True)
    self.control(tone, "Cân bằng histogram", self.histogram, 0, .55, .05, editable=True)
    self.control(tone, "Unsharp Masking", self.sharpen, 0, .7, .05, editable=True)

    damage = card(side, "Hư hỏng")
    ttk.Checkbutton(damage, text="Giảm chấm sáng/tối", variable=self.dots_enabled).pack(anchor="w")
    self.control(damage, "Ngưỡng chấm", self.dot_threshold, 15, 100, 1)
    self.control(damage, "Ngưỡng vết xước", self.scratch_threshold, 12, 100, 1)
    buttons = ttk.Frame(damage, style="Panel.TFrame")
    buttons.pack(fill="x", pady=(4, 0))
    ttk.Button(buttons, text="Tìm vết xước", command=self.detect).pack(side="left", fill="x", expand=True)
    ttk.Button(buttons, text="Bỏ xước", command=self.clear_scratches).pack(side="left", padx=(4, 0))
    marks = card(side, "Vùng xử lý")
    ttk.Combobox(marks, textvariable=self.tool, state="readonly", values=(
        "Khoanh chữ nhật", "Cọ vùng hỏng", "Bảo vệ chi tiết", "Tẩy dấu",
        "Chọn theo điểm", "Chọn nguồn ghép", "Lấy mẫu màu bong",
    )).pack(fill="x")
    self.control(marks, "Bán kính cọ", self.brush, 1, 120, 1)
    self.control(marks, "Độ lan khi chọn điểm", self.tolerance, 3, 75, 1)
    actions = ttk.Frame(marks, style="Panel.TFrame")
    actions.pack(fill="x", pady=(4, 0))
    ttk.Button(actions, text="Gợi ý nguồn LBPH", command=self.find_source).pack(side="left", fill="x", expand=True)
    ttk.Button(actions, text="Bỏ nguồn", command=self.clear_donor).pack(side="left", padx=(4, 0))
    actions = ttk.Frame(marks, style="Panel.TFrame")
    actions.pack(fill="x", pady=(4, 0))
    ttk.Button(actions, text="Nhập mask", command=self.load_mask).pack(side="left", fill="x", expand=True)
    ttk.Button(actions, text="Xóa dấu", command=self.clear_marks).pack(side="left", padx=(4, 0))
    actions = ttk.Frame(marks, style="Panel.TFrame")
    actions.pack(fill="x", pady=(4, 0))
    ttk.Button(actions, text="Giữ mảng sáng", command=lambda: self.refine("bright")).pack(side="left", fill="x", expand=True)
    ttk.Button(actions, text="Giữ mảng tối", command=lambda: self.refine("dark")).pack(side="left", padx=(4, 0))
    actions = ttk.Frame(marks, style="Panel.TFrame")
    actions.pack(fill="x", pady=(4, 0))
    ttk.Button(actions, text="Quét vùng hư nặng", command=self.scan_damage).pack(side="left", fill="x", expand=True)
    ttk.Combobox(actions, textvariable=self.wear_polarity, state="readonly", width=8,
                 values=("Vết sáng", "Vết tối", "Cả hai", "Nứt mảnh")).pack(side="left", padx=(4, 0))
    ttk.Button(marks, text="Bỏ mẫu màu bong", command=self.clear_wear_sample).pack(fill="x", pady=(4, 0))
    analysis = card(side, "Phân tích")
    ttk.Button(analysis, text="Phổ Fourier", command=self.show_fourier).pack(side="left")
    ttk.Button(analysis, text="Phân loại LBPH/SVM", command=self.show_svm).pack(side="right")

    views = ttk.Frame(body)
    views.pack(side="left", fill="both", expand=True)
    options = ttk.Frame(views)
    options.pack(fill="x", pady=(1, 5))
    self.mask_toggle = ttk.Checkbutton(options, text="Hiện mặt nạ", variable=self.show_masks,
                                       command=self.schedule_render, style="Canvas.TCheckbutton")
    self.mask_toggle.pack(side="left")
    self.legend = ttk.Label(options, text=RESTORE_LEGEND, style="Muted.TLabel")
    self.legend.pack(side="left", padx=10)
    self.panes = panes = ttk.Frame(views)
    panes.pack(fill="both", expand=True)
    panes.rowconfigure(1, weight=1)
    panes.columnconfigure((0, 2), weight=1, uniform="view")
    self.headers, canvases = [], []
    for index, title in enumerate(("Ảnh đầu vào", "Mặt nạ đã xác nhận", "Kết quả")):
        pad = (0 if index == 0 else 5, 0 if index == 2 else 5)
        header = ttk.Label(panes, text=title, style="Pane.TLabel")
        header.grid(row=0, column=index, sticky="ew", padx=pad)
        self.headers.append(header)
        canvas = tk.Canvas(panes, bg=VIEW, highlightthickness=1, highlightbackground=LINE)
        canvas.grid(row=1, column=index, sticky="nsew", padx=pad)
        canvas.bind("<Configure>", lambda _: self.schedule_render())
        canvases.append(canvas)
    self.left, self.middle, self.right = canvases
    self.middle.grid_remove()
    self.headers[1].grid_remove()
    for canvas in (self.left, self.right):
        canvas.bind("<Button-1>", self.press)
        canvas.bind("<B1-Motion>", self.drag)
        canvas.bind("<ButtonRelease-1>", self.release)
    self.left.bind("<Button-3>", self.removal.press)
    self.bind("<MouseWheel>", self.scroll_controls, add="+")
    self.bind("<Control-o>", lambda _: self.open_image())
    self.bind("<Control-s>", lambda _: self.save_result())


def build_removal(app):
    editor = app.removal
    panel = app.object_panel
    editor.sections = {name: ttk.Frame(panel) for name in ("select", "repair", "done")}
    choose = card(editor.sections["select"], "Chọn vật thể")
    picker = ttk.Combobox(choose, textvariable=editor.tool, state="readonly", values=(
        "Chủ thể", "Seed", "Cọ tô", "Cọ tẩy"))
    picker.pack(fill="x", pady=(0, 6))
    editor.tool.trace_add("write", editor.change_tool)
    for title, variable, low, high in ((editor.amount_title, editor.amount, 0, 255),
                                       (editor.radius_title, editor.radius, 1, 120)):
        row = ttk.Frame(choose, style="Panel.TFrame")
        row.pack(fill="x")
        title_label = ttk.Label(row, textvariable=title, style="Panel.TLabel")
        title_label.pack(side="left")
        ttk.Spinbox(row, textvariable=variable, from_=low, to=high, width=5, increment=1,
                    state="readonly", justify="right").pack(side="right")
        tk.Scale(choose, from_=low, to=high, variable=variable, orient="horizontal",
                 showvalue=False, bg=ACCENT, troughcolor=FIELD, activebackground="#8cf3d6",
                 highlightthickness=0, borderwidth=0, sliderrelief="flat", sliderlength=16, width=10).pack(fill="x", pady=(3, 8))
    ttk.Label(choose, textvariable=editor.hint, wraplength=290, style="Hint.TLabel").pack(anchor="w")
    row = ttk.Frame(choose, style="Panel.TFrame")
    row.pack(fill="x", pady=(8, 0))
    ttk.Button(row, text="Xóa vùng chọn", command=editor.clear).pack(side="left", expand=True, fill="x")
    ttk.Button(row, text="Lưu nhãn PNG", command=editor.save_sticker).pack(
        side="left", expand=True, fill="x", padx=(4, 0))

    repair = card(editor.sections["repair"], "Chỉnh nền từng phần")
    ttk.Label(repair, text="Khoanh nền mẫu bên trái và phần muốn sửa bên phải. "
              "Kéo lại để thay đổi từng khung.", style="Hint.TLabel", wraplength=284).pack(anchor="w")
    for text, command in (("Điền phần này", editor.fill), ("Lùi một phần", editor.undo_fill),
                          ("Bỏ hai khung", editor.clear_boxes), ("Sửa lại mặt nạ", editor.cancel)):
        ttk.Button(repair, text=text, command=command).pack(fill="x", pady=(6, 0))

    done = card(editor.sections["done"], "Ảnh sau khôi phục")
    for text, command in (("Chỉnh nền", editor.resume), ("Sửa lại mặt nạ", editor.cancel),
                          ("Lưu nhãn PNG", editor.save_sticker)):
        ttk.Button(done, text=text, command=command).pack(fill="x", pady=(5, 0))
