"""Giao diện đồ án Nhóm 26: Xóa vật thể & Phục chế ảnh cũ.
Đặt cùng thư mục với project.py và chạy: python giao_dien.py
"""
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk

import project

BG = "#263241"
IMAGES = [("Ảnh", "*.jpg *.jpeg *.png *.bmp")]
COLORS = np.array([[35, 135, 255], [42, 215, 136], [171, 102, 255], [240, 181, 32]])
HINTS = {
    "subject": "Trái: chọn | Phải: thêm seed | Shift+trái: loại nền | Ctrl+trái: tách nhãn.",
    "region": "Trái: seed mới | Phải: thêm seed.",
    "paint": "Kéo chuột trái trên ảnh trái để tô.",
    "erase": "Kéo chuột trái trên ảnh trái để tẩy.",
    "rect": "Kéo NỀN MẪU (tránh vùng đỏ) bên trái và VÙNG CẦN SỬA bên phải, rồi bấm 'Điền lại vùng đã khoanh'.",
    "brush": "Kéo chuột trái trên ảnh trái để tô thêm mặt nạ.",
    "point": "Click vào vùng cần xóa trên ảnh trái.",
    "box": "Kéo khung vàng quanh vật thể trên ảnh trái.",
}


def u8(a):
    """Chuyển ảnh float [0, 1] (2D hoặc 3D) sang uint8 3 kênh RGB."""
    arr = np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8)
    return np.repeat(arr[..., None], 3, axis=2) if arr.ndim == 2 else arr


def rgba_u8(a):
    """Chuyển ảnh RGBA float [0, 1] sang uint8."""
    return np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8)


def f32(a):
    """Chuyển ảnh uint8 [0, 255] sang float32 [0, 1]."""
    return a.astype(np.float32) / 255.0


class App:
    def __init__(self, root):
        self.root = root
        root.title("Phục chế ảnh cũ & xóa vật thể - Nhóm 26")
        root.geometry("1360x780")
        root.minsize(980, 620)

        # Trạng thái ảnh & lịch sử Undo/Redo
        self.image = self.original = self.levels = self.model = None
        self.result = self.base2 = self.area = self.removed = self.kept = None
        self.preview = self.thresh = None
        self.undo_stack, self.redo_stack = [], []
        self.auto_job = None

        # Trạng thái Tab 1 (tọa độ lưu dạng (y, x))
        self.grown = self.edits = self.base = None
        self.seeds, self.background, self.markers, self.rects = [], [], [], {}
        self.active = 1
        self.automatic = True
        self.expansion = None
        self.delta = 15

        # Trạng thái Tab 2 (point lưu dạng (x, y) cho mask_kmeans / archive_refine)
        self.brush = self.raw = self.clean = None
        self.point = self.rect = None

        # Widget điều khiển & bộ nhớ đệm (cache) hiển thị
        self.s, self.w, self.views, self._scrolls = {}, {}, {}, []
        self.drag_start = None
        self._left_src = self._left_size = self._left_small_rgb = self._left_geom = None
        self._left_item = self._left_photo = None
        self._right_src = self._right_size = self._right_small_rgb = self._right_photo = None
        self._thumb_photo = None

        self.build()

    # ---------- Dựng giao diện ----------
    def button(self, parent, text, command):
        ttk.Button(parent, text=text, command=command).pack(fill="x", pady=1)

    def slider(self, parent, key, label, lo, hi, value, release=None, resolution=1):
        self.s[key] = tk.IntVar(value=value)
        scale = tk.Scale(
            parent, label=label, from_=lo, to=hi, resolution=resolution,
            orient="horizontal", variable=self.s[key],
        )
        scale.pack(fill="x")
        self.w[key] = scale
        if release:
            scale.bind(
                "<ButtonRelease-1>",
                lambda _e, sc=scale, fn=release: (
                    self.run(fn) if str(sc["state"]) != "disabled" else None
                ),
            )

    def radios(self, parent, var, items, command):
        for text, value in items:
            ttk.Radiobutton(
                parent, text=text, value=value, variable=var, command=command
            ).pack(anchor="w")

    def group(self, parent, title):
        box = ttk.LabelFrame(parent, text=title, padding=4)
        box.pack(fill="x", pady=3)
        return box

    def make_scrollable_tab(self, title):
        """Tạo tab có thanh cuộn dọc độc lập, giữ cố định tiêu đề tab phía trên."""
        outer = ttk.Frame(self.tabs)
        self.tabs.add(outer, text=title)
        canvas = tk.Canvas(outer, width=326, highlightthickness=0)
        bar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = ttk.Frame(canvas, padding=4)
        win_id = canvas.create_window(0, 0, window=inner, anchor="nw")
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win_id, width=e.width))
        self._scrolls.append(canvas)
        return inner

    def _on_wheel(self, event):
        if not self._scrolls:
            return
        canvas = self._scrolls[self.tabs.index("current")]
        if canvas.yview() == (0.0, 1.0):
            return
        num = getattr(event, "num", None)
        if num == 4:
            canvas.yview_scroll(-1, "units")
        elif num == 5:
            canvas.yview_scroll(1, "units")
        elif getattr(event, "delta", 0):
            canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def build(self):
        # Thanh công cụ chung phía trên
        top = ttk.Frame(self.root, padding=3)
        top.pack(fill="x")
        for text, command in [
            ("Mở ảnh", self.open),
            ("Lưu ảnh kết quả", self.save),
            ("Hoàn tác", self.undo),
            ("Làm lại", self.redo),
            ("Khôi phục ảnh gốc", self.reset),
            ("Chuyển kết quả làm ảnh đầu vào", self.accept),
        ]:
            ttk.Button(top, text=text, command=command).pack(side="left", padx=2)

        # Thanh trạng thái phía dưới
        self.status = tk.StringVar(value="Hãy mở một ảnh.")
        ttk.Label(
            self.root, textvariable=self.status, relief="sunken",
            anchor="w", padding=(4, 2),
        ).pack(side="bottom", fill="x")

        # Cột trái: thanh tab cố định ở trên, nội dung mỗi tab cuộn độc lập
        left = ttk.Frame(self.root)
        left.pack(side="left", fill="y")
        self.tabs = ttk.Notebook(left)
        self.tabs.pack(fill="both", expand=True)
        tab1 = self.make_scrollable_tab("Xóa vật thể")
        tab2 = self.make_scrollable_tab("Phục chế ảnh cũ")
        self.build_removal(tab1)
        self.build_archive(tab2)

        def bind_scroll(_event):
            left.bind_all("<MouseWheel>", self._on_wheel)
            left.bind_all("<Button-4>", self._on_wheel)
            left.bind_all("<Button-5>", self._on_wheel)

        def unbind_scroll(_event):
            left.unbind_all("<MouseWheel>")
            left.unbind_all("<Button-4>")
            left.unbind_all("<Button-5>")

        left.bind("<Enter>", bind_scroll)
        left.bind("<Leave>", unbind_scroll)

        # Hai khung hiển thị tự co giãn cân đối bên phải
        area = ttk.Frame(self.root)
        area.pack(fill="both", expand=True)
        area.rowconfigure(1, weight=1)
        self.titles, self.canvases = [], []
        for i in range(2):
            area.columnconfigure(i, weight=1, uniform="view")
            lbl = ttk.Label(area, font=("Segoe UI", 10, "bold"))
            lbl.grid(row=0, column=i, pady=(2, 1))
            self.titles.append(lbl)
            c = tk.Canvas(area, bg=BG, highlightthickness=0)
            c.grid(row=1, column=i, sticky="nsew", padx=2, pady=(0, 2))
            c.bind("<Configure>", lambda _e: self.render())
            c.bind("<Button-1>", self.press)
            c.bind("<B1-Motion>", self.motion)
            c.bind("<ButtonRelease-1>", self.release)
            c.bind("<Button-3>", self.right_click)
            self.canvases.append(c)

        self.tabs.bind("<<NotebookTabChanged>>", self.on_tab_change)
        self.set_states()
        self.render()

    def build_removal(self, tab):
        box = self.group(tab, "Tiền xử lý & phân đoạn phụ")
        self.median = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            box, text="Lọc trung vị 3×3 (use_median)", variable=self.median,
            command=lambda: self.run(self.change_median),
        ).pack(anchor="w")
        self.slider(box, "size", "Kích thước cửa sổ (lẻ)", 3, 51, 11, resolution=2)
        self.slider(box, "c", "Hằng số C", 0, 25, 2)
        self.button(box, "Xem trước Otsu", lambda: self.run(self.threshold, True))
        self.button(box, "Xem trước ngưỡng thích nghi", lambda: self.run(self.threshold, False))
        self.button(box, "Tự chọn tham số", lambda: self.run(self.auto1))

        box = self.group(tab, "Chọn vật thể")
        self.tool = tk.StringVar(value="subject")
        self.radios(
            box, self.tool,
            [
                ("Chọn chủ thể (tự động)", "subject"),
                ("Region Growing", "region"),
                ("Cọ tô", "paint"),
                ("Cọ tẩy", "erase"),
                ("Khoanh vùng để sửa lại", "rect"),
            ],
            self.change_tool,
        )
        self.slider(box, "level", "Độ lan", 0, 255, 128, self.level_changed)
        self.slider(box, "radius1", "Bán kính cọ (px)", 1, 60, 5)

        box = self.group(tab, "Nhãn cắt")
        self.label_title = ttk.Label(box, text="Nhãn tách nền")
        self.label_title.pack()
        self.thumb = tk.Canvas(box, width=270, height=150, bg=BG, highlightthickness=0)
        self.thumb.pack(pady=2)
        self.button(box, "Lưu nhãn PNG", self.save_label)

        box = self.group(tab, "Xóa & vá")
        self.button(box, "Xóa vật thể", lambda: self.run(self.remove))
        self.button(box, "Điền lại vùng đã khoanh", lambda: self.run(self.repair))
        self.button(box, "Bỏ chọn", self.clear1_action)

    def build_archive(self, tab):
        box = self.group(tab, "Tự động (Region 3)")
        self.button(box, "Tự phục chế", self.auto_restore)
        self.auto_on_open = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            box, text="Tự phục chế khi mở ảnh", variable=self.auto_on_open
        ).pack(anchor="w", pady=(1, 2))
        self.button(box, "Tự tối ưu tham số", lambda: self.run(self.auto2))
        self.button(box, "Tối ưu (GT)", lambda: self.run(self.auto_gt))
        self.button(box, "PSNR / SSIM", lambda: self.run(self.metrics))

        box = self.group(tab, "1. Phân đoạn")
        self.mode = tk.StringVar(value=project.MODES[0])
        self.tool2 = tk.StringVar(value="brush")
        self.otsu = tk.BooleanVar(value=False)
        self.bright = tk.BooleanVar(value=False)
        combo = ttk.Combobox(box, textvariable=self.mode, values=project.MODES, state="readonly")
        combo.pack(fill="x")
        combo.bind("<<ComboboxSelected>>", lambda _e: self.run(self.make_mask))
        for text, var in (("Dùng Otsu", self.otsu), ("Vật thể sáng hơn nền", self.bright)):
            ttk.Checkbutton(
                box, text=text, variable=var, command=lambda: self.run(self.make_mask)
            ).pack(anchor="w")
        self.radios(
            box, self.tool2,
            [("Cọ", "brush"), ("Tẩy", "erase"), ("Chấm", "point"), ("Khung", "box")],
            lambda: self.status.set(HINTS[self.tool2.get()]),
        )
        self.slider(box, "brush", "Bán kính cọ", 1, 40, 8)
        self.slider(box, "t", "Ngưỡng T", 0, 255, 75, self.make_mask)
        self.slider(box, "tk", "Kernel Top/Black-Hat (lẻ)", 3, 51, 13, self.make_mask, resolution=2)
        self.slider(box, "tol", "Dung sai Region Growing", 1, 80, 20, self.make_mask)
        self.slider(box, "k", "Số cụm K-Means", 2, 8, 4, self.make_mask)

        box = self.group(tab, "2. Hình thái học")
        self.slider(box, "open", "Opening (1 = tắt, lẻ)", 1, 15, 3, self.refine, resolution=2)
        self.slider(box, "close", "Closing (1 = tắt, lẻ)", 1, 21, 5, self.refine, resolution=2)
        self.slider(box, "dilate", "Dilation (1 = tắt, lẻ)", 1, 15, 5, self.refine, resolution=2)
        self.select = tk.StringVar(value="all")
        self.show = tk.StringVar(value="Mặt nạ sạch")
        self.radios(
            box, self.select,
            [("Tất cả", "all"), ("Lớn nhất", "largest"), ("Vùng chấm", "click")],
            lambda: self.run(self.refine),
        )
        view = ttk.Combobox(
            box, textvariable=self.show, state="readonly",
            values=["Mặt nạ sạch", "Mặt nạ thô", "Không hiện"],
        )
        view.pack(fill="x")
        view.bind("<<ComboboxSelected>>", lambda _e: self.render())

        box = self.group(tab, "3. Inpainting")
        self.method = tk.StringVar(value="Telea")
        self.radios(
            box, self.method,
            [(m, m) for m in ("Telea", "Navier-Stokes", "Ghép mảng")], None,
        )
        self.slider(box, "radius", "Bán kính R", 1, 10, 3)
        self.button(box, "Xóa vùng mặt nạ", lambda: self.run(self.inpaint))
        self.button(box, "Xóa mặt nạ / cọ", self.clear2_action)

        box = self.group(tab, "4. Khử nhiễu + 5. Tăng cường")
        self.slider(box, "median", "Median (1 = tắt, lẻ)", 1, 7, 3, self.make_preview, resolution=2)
        self.slider(box, "h", "NLM h (0 = tắt)", 0, 12, 7, self.make_preview)
        self.slider(box, "clip", "CLAHE clipLimit x10", 0, 50, 20, self.make_preview)
        self.slider(box, "gamma", "Gamma x100", 40, 200, 100, self.make_preview)
        self.slider(box, "alpha", "Độ nét alpha x10", 0, 8, 4, self.make_preview)
        self.button(box, "Xem trước bước 4 + 5", lambda: self.run(self.make_preview))
        self.button(box, "Áp dụng bước 4 + 5", lambda: self.run(self.apply_preview))

    # ---------- Điều phối & lịch sử Undo/Redo ----------
    def _cancel_auto_job(self):
        if self.auto_job is not None:
            self.root.after_cancel(self.auto_job)
            self.auto_job = None

    def run(self, action, *args):
        if self.image is None:
            self.status.set("Hãy mở ảnh trước.")
            return
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        start = time.time()
        try:
            message = action(*args)
            if message:
                self.status.set(f"{message}  ({(time.time() - start) * 1000:.0f} ms)")
        except Exception as error:
            self.status.set(f"Lỗi: {error}")
            messagebox.showerror("Lỗi", str(error))
        finally:
            self.root.config(cursor="")
        self.render()

    def state(self):
        return {
            "image": self.image,
            "result": self.result,
            "base2": self.base2,
            "area": None if self.area is None else self.area.copy(),
            "removed": None if self.removed is None else self.removed.copy(),
            "kept": None if self.kept is None else self.kept.copy(),
            "preview": self.preview,
            "thresh": None if self.thresh is None else self.thresh.copy(),
            "use_median": self.median.get(),
            # Tab 1
            "grown": None if self.grown is None else self.grown.copy(),
            "edits": None if self.edits is None else self.edits.copy(),
            "base": None if self.base is None else self.base.copy(),
            "seeds": list(self.seeds),
            "background": list(self.background),
            "markers": list(self.markers),
            "active": self.active,
            "rects": dict(self.rects),
            # Tab 2
            "brush": None if self.brush is None else self.brush.copy(),
            "raw": None if self.raw is None else self.raw.copy(),
            "clean": None if self.clean is None else self.clean.copy(),
            "point": self.point,
            "rect": self.rect,
        }

    def remember(self):
        self.undo_stack = (self.undo_stack + [self.state()])[-15:]
        self.redo_stack = []

    def restore(self, st):
        changed = (st["image"] is not self.image) or (st["use_median"] != self.median.get())
        self.image = st["image"]
        self.result = st["result"]
        self.base2 = st["base2"]
        self.area = None if st["area"] is None else st["area"].copy()
        self.removed = None if st["removed"] is None else st["removed"].copy()
        self.kept = None if st["kept"] is None else st["kept"].copy()
        self.preview = st["preview"]
        self.thresh = None if st["thresh"] is None else st["thresh"].copy()
        self.median.set(st["use_median"])
        self.grown = None if st["grown"] is None else st["grown"].copy()
        self.edits = None if st["edits"] is None else st["edits"].copy()
        self.base = None if st["base"] is None else st["base"].copy()
        self.seeds = list(st["seeds"])
        self.background = list(st["background"])
        self.markers = list(st["markers"])
        self.active = st["active"]
        self.rects = dict(st["rects"])
        self.brush = None if st["brush"] is None else st["brush"].copy()
        self.raw = None if st["raw"] is None else st["raw"].copy()
        self.clean = None if st["clean"] is None else st["clean"].copy()
        self.point = st["point"]
        self.rect = st["rect"]
        if changed:
            self.levels = project.pixel_levels(self.image, use_median=self.median.get())
            self.model = None
            self._left_src = None
        self._right_src = None

    def undo(self):
        self._cancel_auto_job()
        if not self.undo_stack:
            self.status.set("Không còn gì để hoàn tác.")
            return
        self.redo_stack.append(self.state())
        self.restore(self.undo_stack.pop())
        self.status.set("Đã hoàn tác.")
        self.render()

    def redo(self):
        self._cancel_auto_job()
        if not self.redo_stack:
            self.status.set("Không còn gì để làm lại.")
            return
        self.undo_stack.append(self.state())
        self.restore(self.redo_stack.pop())
        self.status.set("Đã làm lại.")
        self.render()

    def invalidate_cache(self):
        self._left_src = self._left_size = self._left_small_rgb = self._left_geom = None
        self._right_src = self._right_size = self._right_small_rgb = None

    def set_image(self, image, reset_auto=False, redraw=True):
        self.image = image
        self.levels = project.pixel_levels(image, use_median=self.median.get())
        self.model = None
        self.result = self.base2 = self.area = self.removed = self.kept = None
        self.preview = self.thresh = None
        if reset_auto:
            self.expansion = None
            self.delta = 15
            self.s["level"].set(128 if self.automatic else 15)
        self.clear1()
        self.clear2()
        self.invalidate_cache()
        if redraw:
            self.render()

    def open(self):
        path = filedialog.askopenfilename(filetypes=IMAGES)
        if not path:
            return
        self._cancel_auto_job()
        try:
            image = project.read_image(path)
        except Exception as error:
            self.status.set(f"Lỗi mở ảnh: {error}")
            messagebox.showerror("Lỗi mở ảnh", str(error))
            return
        self.original = image
        self.undo_stack, self.redo_stack = [], []
        self.set_image(image, reset_auto=True)
        hint = HINTS[self.tool.get() if self.on_tab1() else self.tool2.get()]
        self.status.set(f"Đã mở ảnh {image.shape[1]}×{image.shape[0]}. {hint}")
        if self.auto_on_open.get():
            self.auto_job = self.root.after(200, self.auto_restore)

    def output(self):
        """Ảnh đang xuất: ưu tiên preview → result → image."""
        for img in (self.preview, self.result, self.image):
            if img is not None:
                return img
        return None

    def reset(self):
        self._cancel_auto_job()
        if self.original is None:
            self.status.set("Hãy mở ảnh trước.")
            return
        self.remember()
        self.set_image(self.original, reset_auto=True)
        self.status.set("Đã trở về ảnh gốc.")

    def accept(self):
        self._cancel_auto_job()
        if self.image is None or (self.result is None and self.preview is None):
            self.status.set("Chưa có kết quả.")
            return
        img = self.output()
        self.remember()
        self.set_image(img, reset_auto=False)
        self.status.set("Đã chuyển kết quả làm ảnh đầu vào.")

    def _save_to(self, path):
        Image.fromarray(u8(self.output())).save(path)
        return f"Đã lưu {path}"

    def save(self):
        if self.image is None:
            self.status.set("Hãy mở ảnh trước.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")],
        )
        if path:
            self.run(self._save_to, path)

    def on_tab_change(self, _event=None):
        if not hasattr(self, "canvases"):
            return
        self.drag_start = None
        if self.image is not None:
            tool = self.tool.get() if self.on_tab1() else self.tool2.get()
            if self.on_tab1() and tool == "rect" and self.area is None:
                self.status.set("Hãy bấm 'Xóa vật thể' trước khi dùng 'Khoanh vùng để sửa lại'.")
            else:
                self.status.set(HINTS[tool])
        self.render()

    # ---------- Tab 1: Xóa vật thể ----------
    def clear1(self):
        if self.image is None:
            return
        shape = self.image.shape[:2]
        self.grown, self.edits = np.zeros((2, *shape), np.int32)
        self.seeds, self.background, self.markers = [], [], []
        self.active, self.base, self.rects, self.thresh = 1, None, {}, None

    def clear1_action(self):
        if self.image is None:
            self.status.set("Hãy mở ảnh trước.")
            return
        self.clear1()
        self.status.set("Đã bỏ chọn vùng.")
        self.render()

    def masks(self):
        labels = np.where(self.edits, self.edits, self.grown)
        selected = labels == self.active
        return labels, selected, (labels > 0) & ~selected

    def set_states(self):
        tool = self.tool.get()
        self.w["level"].config(state="normal" if tool in ("subject", "region") else "disabled")
        self.w["radius1"].config(state="normal" if tool in ("paint", "erase") else "disabled")

    def change_tool(self):
        tool = self.tool.get()
        prev_auto = self.automatic
        self.set_states()
        if tool == "rect":
            self.thresh = None
        if tool in ("subject", "region"):
            self.automatic = tool == "subject"
            self.w["level"].config(label="Độ lan" if self.automatic else "Độ chênh")
            if prev_auto != self.automatic:
                value = (128 if self.expansion is None else self.expansion) if self.automatic else self.delta
                self.s["level"].set(value)
                if self.image is not None:
                    self.background, self.markers, self.active = [], [], 1
                    self.edits[self.edits > 1] = 1
                    self.run(self.regrow)
        if tool == "rect" and self.image is not None and self.area is None:
            self.status.set("Hãy bấm 'Xóa vật thể' trước khi dùng 'Khoanh vùng để sửa lại'.")
        else:
            self.status.set(HINTS[tool])
        self.render()

    def ensure_model(self):
        if self.model is None:
            self.model = project.subject_map(self.levels)
            _, score, t = self.model
            if self.expansion is None:
                self.expansion = 128 + round(0.45 * t) if np.median(score) < 0.2 * t else 128
                if self.automatic:
                    self.s["level"].set(self.expansion)

    def change_median(self):
        self.levels = project.pixel_levels(self.image, use_median=self.median.get())
        self.model = None
        if self.automatic:
            self.ensure_model()
        self.regrow()
        return "Đã cập nhật lọc trung vị 3×3."

    def level_changed(self):
        value = self.s["level"].get()
        if self.automatic:
            self.expansion = value
        else:
            self.delta = value
        return self.regrow()

    def regrow(self, recompute=True):
        if not self.seeds:
            return None
        if not self.automatic:
            self.grown = np.zeros(self.image.shape[:2], np.int32)
            for seed in self.seeds:
                self.grown |= project.region_growing(self.levels, seed, self.s["level"].get())
            return "Đã cập nhật vùng chọn (Region Growing)."
        self.ensure_model()
        if recompute or self.base is None:
            self.base = project.subject_mask(
                self.levels, self.model, self.seeds + self.markers, self.s["level"].get()
            )
        self.grown = project.split_labels(
            self.base, self.model[0], self.seeds, self.markers, self.background
        )
        return "Đã cập nhật vùng chọn."

    def threshold(self, use_otsu):
        gray = (
            self.image @ np.array([0.299, 0.587, 0.114])
            if self.image.ndim == 3
            else self.image
        )
        gray = project.pixel_levels(gray, use_median=self.median.get())
        if use_otsu:
            t = project.otsu(gray)
            self.thresh = gray >= t
            return f"Otsu: t = {t}"
        size = self.odd("size")
        self.s["size"].set(size)
        c = self.s["c"].get()
        self.thresh = project.adaptive_threshold(gray, size, c)
        return f"Ngưỡng thích nghi: cửa sổ {size}, C = {c}"

    def auto1(self):
        p = project.auto_params_object_removal(self.image)
        self.median.set(p["use_median"])
        self.s["size"].set(p["adaptive_size"])
        self.s["c"].set(p["adaptive_c"])
        self.delta, self.expansion = p["delta"], p["expansion"]
        self.s["level"].set(self.expansion if self.automatic else self.delta)
        self.change_median()
        return (
            f"Tự chọn: use_median={p['use_median']}, size={p['adaptive_size']}, c={p['adaptive_c']}, "
            f"delta={self.delta}, expansion={self.expansion}, "
            f"noise_sigma={p['noise_sigma']:.2f}, impulse_ratio={p['impulse_ratio']:.4f}"
        )

    def remove(self):
        _, mask, other = self.masks()
        if not mask.any() or mask.all() or (mask | other).all():
            self.status.set("Hãy chọn vùng có cả vật thể và nền.")
            return None
        result, area = project.restore_background(self.image, mask, keep=other)
        self.remember()
        self.result, self.area, self.removed, self.kept = result, area, mask.copy(), other.copy()
        self.base2, self.preview, self.thresh, self.rects = result, None, None, {}
        return "Đã xóa vật thể. Chưa đẹp thì chọn 'Khoanh vùng để sửa lại'."

    def repair(self):
        if self.area is None or self.removed is None:
            self.status.set("Cảnh báo: hãy bấm 'Xóa vật thể' trước.")
            return None
        if len(self.rects) < 2:
            self.status.set("Hãy kéo khung ở CẢ HAI ảnh (NỀN MẪU bên trái và VÙNG CẦN SỬA bên phải).")
            return None
        boxes = []
        for i in (1, 0):  # đích (phải), nguồn (trái)
            lo, hi = np.sort(np.array(self.rects[i]), axis=0)
            boxes.append((slice(int(lo[0]), int(hi[0]) + 1), slice(int(lo[1]), int(hi[1]) + 1)))
        target_box, source_box = boxes
        keep, _ = project.protect_neighbors(self.image, self.removed, self.kept)

        if not (self.area & ~keep)[target_box].any():
            msg = "Khung bên phải (VÙNG CẦN SỬA) chưa chứa phần nào của vùng vừa xóa."
            messagebox.showwarning("Vùng cần sửa", msg)
            self.status.set(f"Cảnh báo: {msg}")
            return None

        clean_roi = ~(self.area | keep)[source_box]
        if (
            clean_roi.shape[0] < 3
            or clean_roi.shape[1] < 3
            or not (project.box_sum(clean_roi, 3) == 9).any()
        ):
            msg = "Khung bên trái (NỀN MẪU) bị vùng đã xóa che hoặc quá nhỏ (cần ít nhất mảnh sạch 3×3 px)."
            messagebox.showwarning("Khung mẫu", msg)
            self.status.set(f"Cảnh báo: {msg}")
            return None

        updated, _ = project.fill_part(self.result, self.area, target_box, source_box, keep=keep)
        self.remember()
        self.result = self.base2 = updated
        self.preview, self.rects = None, {}
        return "Đã điền lại vùng đã khoanh."

    def _save_label_to(self, path):
        rgba = project.sticker(self.image, self.masks()[1])
        Image.fromarray(rgba_u8(rgba), "RGBA").save(path)
        return f"Đã lưu nhãn {path}"

    def save_label(self):
        if self.image is None or not self.masks()[1].any():
            self.status.set("Chưa có nhãn để lưu.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path:
            self.run(self._save_label_to, path)

    # ---------- Tab 2: Phục chế ảnh cũ ----------
    def clear2(self):
        if self.image is None:
            return
        shape = self.image.shape[:2]
        self.brush = np.zeros(shape, np.int8)
        self.raw, self.clean = np.zeros((2, *shape), bool)
        self.point = self.rect = self.preview = None

    def clear2_action(self):
        if self.image is None:
            self.status.set("Hãy mở ảnh trước.")
            return
        self.clear2()
        self.status.set("Đã xóa mặt nạ / cọ.")
        self.render()

    def odd(self, key):
        value = self.s[key].get()
        return value if value % 2 else value + 1

    def make_mask(self):
        img, mode, t = u8(self.image), self.mode.get(), self.s["t"].get()
        auto, pending_hint = np.zeros(img.shape[:2], bool), None
        if mode.startswith(("Top-Hat", "Black-Hat")):
            auto = project.mask_scratch(img, t, self.odd("tk"), mode.startswith("Black"))
        elif mode == "Phân ngưỡng":
            auto = project.mask_threshold(img, t, self.otsu.get(), self.bright.get())
        elif mode in ("Region Growing", "K-Means"):
            if self.point is None:
                pending_hint = "Chọn công cụ 'Chấm' rồi click vào vùng cần xóa."
            elif mode == "K-Means":
                auto = project.mask_kmeans(img, self.s["k"].get(), self.point)
            else:
                # Tab 2 lưu point dạng (x, y) nên phải đảo thành (y, x) cho region_growing
                auto = project.region_growing(img, self.point[::-1], self.s["tol"].get())
        elif mode in ("Watershed", "GrabCut"):
            if self.rect is None:
                pending_hint = "Chọn công cụ 'Khung' rồi kéo quanh vật thể."
            else:
                fn = project.mask_watershed if mode == "Watershed" else project.mask_grabcut
                auto = fn(img, self.rect)
        self.raw = (auto | (self.brush > 0)) & (self.brush >= 0)
        ok, refine_msg = self._do_refine()
        if pending_hint:
            self.status.set(pending_hint)
            return None
        if not ok:
            self.status.set(refine_msg)
            return None
        return f"Đã tạo mặt nạ (phủ {self.clean.mean():.1%} ảnh)."

    def _do_refine(self):
        self.clean = project.archive_refine(
            self.raw, self.odd("open"), self.odd("close"), self.odd("dilate"),
            self.select.get(), self.point,
        )
        if self.select.get() == "click":
            if self.point is None:
                return False, "Hãy chọn công cụ 'Chấm' rồi click vào vùng mặt nạ."
            if self.raw.any() and not self.clean.any():
                return False, "Cảnh báo: điểm chấm không nằm trên vùng mặt nạ nên mặt nạ đang rỗng."
        return True, "Đã cập nhật mặt nạ."

    def refine(self):
        ok, msg = self._do_refine()
        if not ok:
            self.status.set(msg)
            return None
        return msg

    def inpaint(self):
        if not self.clean.any():
            self.status.set("Mặt nạ đang trống.")
            return None
        out = f32(
            project.archive_inpaint(
                u8(self.image), self.clean, self.s["radius"].get(), self.method.get()
            )
        )
        self.remember()
        self.result = self.base2 = out
        self.preview = self.thresh = self.area = self.removed = self.kept = None
        return f"Inpainting {self.method.get()} xong."

    def make_preview(self):
        source = u8(self.image if self.base2 is None else self.base2)
        median = self.s["median"].get()
        den = project.denoise(source, 1 if median < 3 else self.odd("median"), self.s["h"].get())
        self.preview = f32(
            project.enhance(
                den,
                self.s["clip"].get() / 10.0,
                self.s["gamma"].get() / 100.0,
                self.s["alpha"].get() / 10.0,
            )
        )
        self.thresh = None
        return "Đã cập nhật xem trước bước 4 + 5."

    def apply_preview(self):
        if self.preview is None:
            self.make_preview()
        self.remember()
        self.result, self.preview = self.preview, None
        self.area = self.removed = self.kept = None
        return "Đã áp dụng khử nhiễu và tăng cường."

    def auto_restore(self):
        """Thực hiện đúng pipeline 3 bước tự phục chế từ Region 3 của project.py."""
        self._cancel_auto_job()
        if self.original is None:
            self.status.set("Hãy mở ảnh trước.")
            return
        start = time.time()

        def report(text):
            self.status.set(text)
            self.root.update_idletasks()

        self.root.config(cursor="watch")
        try:
            # Lưu hoàn tác trước khi quay lại ảnh gốc
            self.remember()
            self.set_image(self.original, reset_auto=False, redraw=False)

            report("Tự động 1/3: phân tích ảnh và tìm vết xước...")
            work_u8 = u8(self.image)
            params1 = project.auto_params_archive(work_u8)
            for var, key in (
                (self.mode, "mode"), (self.otsu, "otsu"), (self.bright, "bright"),
                (self.select, "select"), (self.method, "method"),
            ):
                var.set(params1[key])
            for key in ("t", "tk", "tol", "k", "open", "close", "dilate", "radius"):
                self.s[key].set(params1[key])

            mask = project.auto_damage_mask(work_u8, params1)
            ratio = float(mask.mean())

            if 0 < ratio <= project.MAX_SCRATCH_RATIO:
                report(f"Tự động 2/3: lấp vùng hư hỏng ({ratio:.1%} ảnh)...")
                filled_u8 = project._smooth_fill(work_u8, mask)
                self.raw = mask.copy()
                self.clean = mask.copy()
                note = f"đã lấp {ratio:.1%} ảnh"
            else:
                filled_u8 = work_u8
                self.raw = mask.copy() if ratio > 0 else np.zeros(mask.shape, bool)
                self.clean = np.zeros(mask.shape, bool)
                if ratio == 0:
                    note = "không thấy hư hỏng rõ ràng"
                else:
                    note = f"bỏ qua lấp vì mặt nạ quá rộng ({ratio:.1%} > {project.MAX_SCRATCH_RATIO:.0%})"

            report("Tự động 3/3: khử nhiễu và tăng cường (ảnh lớn sẽ lâu)...")
            params2 = project.auto_params_archive(filled_u8)
            params2["clip"], params2["gamma"] = 0, 100  # Giữ nguyên tông ảnh gốc
            for key in ("median", "h", "clip", "gamma", "alpha"):
                self.s[key].set(params2[key])

            median = params2["median"]
            med_k = 1 if median < 3 else (median if median % 2 else median + 1)
            den = project.denoise(filled_u8, med_k, params2["h"])
            enhanced_u8 = project.enhance(
                den,
                params2["clip"] / 10.0,
                params2["gamma"] / 100.0,
                params2["alpha"] / 10.0,
            )

            self.base2 = f32(filled_u8)
            self.result = f32(enhanced_u8)
            self.preview = self.thresh = self.area = self.removed = self.kept = None
            self.invalidate_cache()
            self.status.set(
                f"Tự phục chế xong ({(time.time() - start) * 1000:.0f} ms): {note} | "
                f"sigma={params2['noise_sigma']:.2f}, median={params2['median']}, "
                f"h={params2['h']}, clip={params2['clip'] / 10:.1f}, "
                f"gamma={params2['gamma'] / 100:.2f}, alpha={params2['alpha'] / 10:.1f}"
            )
        except Exception as error:
            self.status.set(f"Lỗi tự phục chế: {error}")
            messagebox.showerror("Lỗi tự phục chế", str(error))
        finally:
            self.root.config(cursor="")
        self.render()

    def auto2(self):
        p = project.auto_params_archive(u8(self.image))
        for var, key in (
            (self.mode, "mode"), (self.otsu, "otsu"), (self.bright, "bright"),
            (self.select, "select"), (self.method, "method"),
        ):
            var.set(p[key])
        keys = (
            "t", "tk", "tol", "k", "open", "close", "dilate",
            "radius", "median", "h", "clip", "gamma", "alpha",
        )
        for key in keys:
            self.s[key].set(p[key])
        self.make_mask()
        self.make_preview()
        return (
            f"Tự tối ưu: noise_sigma={p['noise_sigma']:.2f}, {p['mode']}, {p['method']}, "
            + ", ".join(f"{k}={p[k]}" for k in keys)
        )

    def ask_reference(self):
        path = filedialog.askopenfilename(title="Chọn ảnh chuẩn (Ground Truth)", filetypes=IMAGES)
        return project.archive_rgb(path) if path else None

    def auto_gt(self):
        ref = self.ask_reference()
        if ref is None:
            return None
        start = time.time()
        p = project.auto_optimize_archive_with_gt(
            u8(self.image), ref,
            mask=self.clean if self.clean is not None and self.clean.any() else None,
            method=self.method.get(),
        )
        keys = ("radius", "median", "h", "clip", "gamma", "alpha")
        for key in keys:
            self.s[key].set(p[key])
        self.make_preview()
        elapsed_ms = (time.time() - start) * 1000
        summary = (
            f"radius={p['radius']}, median={p['median']}, h={p['h']}, "
            f"clip={p['clip'] / 10:.1f}, gamma={p['gamma'] / 100:.2f}, alpha={p['alpha'] / 10:.1f}"
        )
        self.status.set(f"Đã tối ưu theo ảnh chuẩn: {summary}  ({elapsed_ms:.0f} ms)")
        self.render()
        messagebox.showinfo("Tối ưu (GT)", f"Hoàn tất sau {elapsed_ms / 1000:.2f}s\n{summary}")
        return None

    def metrics(self):
        ref = self.ask_reference()
        if ref is None:
            return None
        start = time.time()
        psnr, ssim = project.evaluate(ref, u8(self.output()))
        elapsed_ms = (time.time() - start) * 1000
        self.status.set(f"PSNR = {psnr:.2f} dB, SSIM = {ssim:.4f}  ({elapsed_ms:.0f} ms)")
        messagebox.showinfo("Đánh giá", f"PSNR = {psnr:.2f} dB\nSSIM = {ssim:.4f}")
        return None

    # ---------- Hiển thị ----------
    def on_tab1(self):
        return self.tabs.index("current") == 0

    def _apply_overlay(self, base_rgb, tab1, repair_active):
        shown = base_rgb.copy()
        nh, nw = shown.shape[:2]
        h, w = self.image.shape[:2]
        ys = np.arange(nh) * h // nh
        xs = np.arange(nw) * w // nw
        if tab1:
            if repair_active:
                area_s = self.area[ys][:, xs]
                shown[area_s] = (0.5 * shown[area_s] + [127, 20, 15]).astype(np.uint8)
                if self.kept is not None and self.kept.any():
                    kept_s = self.kept[ys][:, xs]
                    shown[kept_s] = (0.5 * shown[kept_s] + [17, 67, 127]).astype(np.uint8)
            else:
                labels, selected, other = self.masks()
                sel_s = selected[ys][:, xs]
                shown[sel_s] = (0.5 * shown[sel_s] + [127, 20, 15]).astype(np.uint8)
                if other.any():
                    oth_s = other[ys][:, xs]
                    lbl_s = labels[ys][:, xs]
                    shown[oth_s] = (
                        0.5 * shown[oth_s] + 0.5 * COLORS[(lbl_s[oth_s] - 1) % 4]
                    ).astype(np.uint8)
        else:
            mask = {"Mặt nạ sạch": self.clean, "Mặt nạ thô": self.raw}.get(self.show.get())
            if mask is not None and mask.any():
                m_s = mask[ys][:, xs]
                shown[m_s] = (0.4 * shown[m_s] + [153, 0, 0]).astype(np.uint8)
        return shown

    def _draw_rect_item(self, i, tag, coords, outline):
        c = self.canvases[i]
        c.delete(tag)
        if i not in self.views:
            return
        _, x0, y0, sx, sy = self.views[i]
        (a, b), (d, e) = coords
        c.create_rectangle(
            x0 + b * sx, y0 + a * sy, x0 + e * sx, y0 + d * sy,
            outline=outline, width=2, tags=tag,
        )

    def render_left_fast(self):
        """Vẽ nhanh khung trái khi kéo cọ (không resize lại ảnh gốc hay dựng thumbnail)."""
        if self._left_item is None or self._left_small_rgb is None or self._left_geom is None:
            return self.render()
        _, _, x0, y0, sx, sy = self._left_geom
        tab1 = self.on_tab1()
        repair_active = tab1 and self.tool.get() == "rect" and self.area is not None
        shown = self._apply_overlay(self._left_small_rgb, tab1, repair_active)
        self._left_photo = ImageTk.PhotoImage(Image.fromarray(shown))
        self.canvases[0].itemconfig(self._left_item, image=self._left_photo)
        self.views[0] = (self._left_photo, x0, y0, sx, sy)

    def render(self):
        if not hasattr(self, "canvases"):
            return
        tab1 = self.on_tab1()
        repair_tool = tab1 and self.tool.get() == "rect"
        repair_active = repair_tool and self.area is not None
        if repair_active:
            self.titles[0].config(text="Ảnh đang xử lý — Kéo chọn NỀN MẪU (tránh vùng đỏ)")
            self.titles[1].config(text="Kết quả — Kéo chọn VÙNG CẦN SỬA")
        elif repair_tool:
            self.titles[0].config(text="Ảnh đang xử lý (cần bấm 'Xóa vật thể' trước khi khoanh)")
            self.titles[1].config(text="Kết quả")
        else:
            self.titles[0].config(text="Ảnh đang xử lý")
            self.titles[1].config(text="Kết quả")

        if self.image is None:
            self.canvases[0].delete("all")
            self.canvases[1].delete("all")
            self.views.clear()
            self.render_thumb()
            return

        if repair_active:
            right = self.result
        else:
            right = self.thresh if tab1 and self.thresh is not None else (
                self.preview if self.preview is not None else self.result
            )

        # Khung trái: luôn hiển thị self.image (không bao giờ đè original)
        c0 = self.canvases[0]
        h, w = self.image.shape[:2]
        cw0, ch0 = max(c0.winfo_width(), 50), max(c0.winfo_height(), 50)
        scale0 = min(cw0 / w, ch0 / h)
        nw0, nh0 = max(1, int(w * scale0)), max(1, int(h * scale0))
        if self._left_src is not self.image or self._left_size != (nw0, nh0):
            self._left_small_rgb = np.array(Image.fromarray(u8(self.image)).resize((nw0, nh0)))
            self._left_src, self._left_size = self.image, (nw0, nh0)
        x0, y0, sx0, sy0 = (cw0 - nw0) // 2, (ch0 - nh0) // 2, nw0 / w, nh0 / h
        shown0 = self._apply_overlay(self._left_small_rgb, tab1, repair_active)
        self._left_photo = ImageTk.PhotoImage(Image.fromarray(shown0))
        c0.delete("all")
        self._left_item = c0.create_image(x0, y0, image=self._left_photo, anchor="nw")
        self._left_geom = (nw0, nh0, x0, y0, sx0, sy0)
        self.views[0] = (self._left_photo, x0, y0, sx0, sy0)

        if repair_active and 0 in self.rects:
            self._draw_rect_item(0, "rect_box", self.rects[0], "lime")
        if tab1:
            for points, mark, color in (
                (self.seeds, "+", "yellow"),
                (self.background, "×", "cyan"),
                (self.markers, "+", "lime"),
            ):
                for py, px in points:
                    c0.create_text(
                        x0 + px * sx0, y0 + py * sy0,
                        text=mark, fill=color, font=("Arial", 18, "bold"),
                    )
        else:
            if self.rect:
                rx, ry, rw, rh = self.rect
                self._draw_rect_item(0, "sel_box", ((ry, rx), (ry + rh, rx + rw)), "yellow")
            if self.point:
                px, py = self.point
                c0.create_text(
                    x0 + px * sx0, y0 + py * sy0,
                    text="+", fill="cyan", font=("Arial", 16, "bold"),
                )

        # Khung phải: kết quả / xem trước / ngưỡng
        c1 = self.canvases[1]
        c1.delete("all")
        self.views.pop(1, None)
        if right is not None:
            rh, rw = right.shape[:2]
            cw1, ch1 = max(c1.winfo_width(), 50), max(c1.winfo_height(), 50)
            scale1 = min(cw1 / rw, ch1 / rh)
            nw1, nh1 = max(1, int(rw * scale1)), max(1, int(rh * scale1))
            if self._right_src is not right or self._right_size != (nw1, nh1):
                arr = right if right.dtype == np.uint8 else u8(right.astype(np.float32))
                self._right_small_rgb = np.array(Image.fromarray(arr).resize((nw1, nh1)))
                self._right_src, self._right_size = right, (nw1, nh1)
            rx0, ry0, sx1, sy1 = (cw1 - nw1) // 2, (ch1 - nh1) // 2, nw1 / rw, nh1 / rh
            self._right_photo = ImageTk.PhotoImage(Image.fromarray(self._right_small_rgb))
            c1.create_image(rx0, ry0, image=self._right_photo, anchor="nw")
            self.views[1] = (self._right_photo, rx0, ry0, sx1, sy1)
            if repair_active and 1 in self.rects:
                self._draw_rect_item(1, "rect_box", self.rects[1], "lime")

        self.render_thumb()

    def render_thumb(self):
        self.thumb.delete("all")
        if self.image is None or self.grown is None:
            self.label_title.config(text="Nhãn tách nền")
            return
        mask = self.masks()[1]
        self.label_title.config(
            text=f"Nhãn {self.active}/{1 + len(self.markers)}" if self.markers else "Nhãn tách nền"
        )
        if mask.any():
            tw = max(self.thumb.winfo_width(), 270)
            th = max(self.thumb.winfo_height(), 150)
            label = Image.fromarray(rgba_u8(project.sticker(self.image, mask)), "RGBA")
            label.thumbnail((tw, th))
            self._thumb_photo = ImageTk.PhotoImage(label)
            self.thumb.create_image(tw // 2, th // 2, image=self._thumb_photo)

    # ---------- Xử lý chuột ----------
    def position(self, event, clamp=False):
        i = self.canvases.index(event.widget)
        if i not in self.views:
            return None
        _, x0, y0, sx, sy = self.views[i]
        y, x = int((event.y - y0) // sy), int((event.x - x0) // sx)
        h, w = self.image.shape[:2]
        if clamp:
            return min(max(y, 0), h - 1), min(max(x, 0), w - 1)
        return (y, x) if 0 <= y < h and 0 <= x < w else None

    def press(self, event):
        self.drag_start = None
        if self.image is None:
            return
        pos, i = self.position(event), self.canvases.index(event.widget)
        if pos is None:
            return
        tab1 = self.on_tab1()
        tool = self.tool.get() if tab1 else self.tool2.get()
        if i == 1 and tool != "rect":
            return
        if tool == "rect":
            if self.area is None:
                self.status.set("Hãy bấm 'Xóa vật thể' trước khi khoanh vùng sửa lại.")
                return
            self.thresh = None
            self.drag_start = pos
            self.rects[i] = (pos, pos)
            self._draw_rect_item(i, "rect_box", self.rects[i], "lime")
            return
        self.drag_start = pos
        if tool in ("paint", "erase", "brush"):
            self.paint(pos)
        elif tool == "point":
            self.point = pos[::-1]  # Lưu (x, y)
            self.run(
                self.make_mask
                if self.mode.get() in ("Region Growing", "K-Means")
                else self.refine
            )
        elif tab1:
            self.click_select(event, pos)

    def click_select(self, event, pos):
        self.thresh = None
        if self.tool.get() == "subject" and (event.state & 0x0005):  # Shift hoặc Ctrl (bỏ qua Caps Lock)
            shift = bool(event.state & 0x0001)
            if not self.seeds:
                self.status.set("Hãy click chọn chủ thể trước khi giữ Shift/Ctrl.")
                return
            if not shift and not self.grown[pos]:
                self.status.set("Ctrl + trái vào vật khác trong vùng đã chọn.")
                return
            if pos in self.seeds + self.markers + self.background:
                return
            (self.background if shift else self.markers).append(pos)
            self.run(self.regrow, False)
            return
        clicked = self.masks()[0][pos]
        if self.markers and clicked > 0:
            self.active = int(clicked)
            self.render()
            return
        self.seeds, self.background, self.markers, self.active = [pos], [], [], 1
        self.edits.fill(0)
        self.run(self.regrow)

    def right_click(self, event):
        if self.image is None or event.widget is not self.canvases[0] or not self.on_tab1():
            return
        pos = self.position(event)
        if pos and self.tool.get() in ("subject", "region"):
            self.thresh = None
            if pos in self.background:
                self.background.remove(pos)
            if pos not in self.seeds + self.markers:
                self.seeds.append(pos)
            self.run(self.regrow)

    def paint(self, pos):
        if self.on_tab1():
            value = self.active if self.tool.get() == "paint" else -1
            project.brush_stroke(self.edits, self.drag_start, pos, self.s["radius1"].get(), value)
        else:
            value = 1 if self.tool2.get() == "brush" else -1
            for layer, ink in ((self.brush, value), (self.raw, value > 0)):
                project.brush_stroke(layer, self.drag_start, pos, self.s["brush"].get(), ink)
            self.clean = self.raw.copy()
        self.drag_start = pos
        self.render_left_fast()

    def motion(self, event):
        if self.drag_start is None:
            return
        pos = self.position(event, clamp=True)
        if pos is None:
            return
        tool = self.tool.get() if self.on_tab1() else self.tool2.get()
        i = self.canvases.index(event.widget)
        if tool == "rect":
            if self.area is None:
                return
            self.rects[i] = (self.drag_start, pos)
            self._draw_rect_item(i, "rect_box", self.rects[i], "lime")
        elif tool in ("paint", "erase", "brush"):
            self.paint(pos)
        elif tool == "box":
            (y, x), (b, a) = self.drag_start, pos
            self.rect = (min(x, a), min(y, b), abs(a - x), abs(b - y))
            rx, ry, rw, rh = self.rect
            self._draw_rect_item(0, "sel_box", ((ry, rx), (ry + rh, rx + rw)), "yellow")

    def release(self, _event):
        if self.drag_start is None:
            return
        self.drag_start = None
        if self.on_tab1():
            if self.tool.get() in ("paint", "erase"):
                self.render_thumb()
                mask = self.masks()[1]
                self.status.set(f"Mask đang phủ {mask.mean():.1%} ảnh.")
            return
        if self.tool2.get() in ("brush", "erase"):
            self.run(self.refine)
        elif self.tool2.get() == "box" and self.rect:
            if min(self.rect[2:]) > 5:
                self.run(self.make_mask)
            else:
                self.rect = None
                self.render()


if __name__ == "__main__":
    window = tk.Tk()
    App(window)
    window.mainloop()