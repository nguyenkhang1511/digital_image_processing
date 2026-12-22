"""Giao diện đồ án. Đặt file này cùng thư mục với Xoa_vat_the.py rồi chạy."""
import ast
import importlib
import types
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk

FOLDER = Path(__file__).resolve().parent


def load_functions(filename):
    """Chỉ nạp phần hàm, bỏ phần chạy thử cuối file (từ dòng `root = tk.Tk()`)."""
    path = FOLDER / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for i, node in enumerate(tree.body):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "root":
            tree.body = tree.body[:i]
            break
    module = types.ModuleType(path.stem)
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


xvt = load_functions("Xoa_vat_the.py")


class App:
    def __init__(self, root):
        self.root = root
        root.title("Phục chế ảnh cũ & xóa vật thể - Nhóm 26")
        root.geometry("1200x720")
        self.original = self.image = None
        self.history, self.views, self.rects = [], {}, {}
        self.tool = tk.StringVar(value="subject")
        self.build_ui()

    # ---------- Giao diện ----------
    def build_ui(self):
        bar = tk.Frame(self.root, padx=8, pady=8)
        bar.pack(side="left", fill="y")

        def group(title):
            box = tk.LabelFrame(bar, text=title, padx=6, pady=4)
            box.pack(fill="x", pady=3)
            return box

        def button(box, text, command):
            tk.Button(box, text=text, command=command, width=24).pack(pady=1)

        box = group("Tệp")
        button(box, "Mở ảnh", self.open_image)
        button(box, "Lưu ảnh kết quả", self.save_image)

        box = group("Công cụ chọn vật thể")
        for text, value in [("Chọn chủ thể (tự động)", "subject"), ("Region Growing", "region"),
                            ("Cọ tô", "paint"), ("Cọ tẩy", "erase"), ("Khoanh vùng để sửa lại", "rect")]:
            tk.Radiobutton(box, text=text, value=value, variable=self.tool,
                           command=self.change_tool).pack(anchor="w")
        self.level = tk.Scale(box, from_=0, to=255, orient="horizontal", label="Độ lan")
        self.level.set(128)
        self.level.pack(fill="x")
        self.level.bind("<ButtonRelease-1>", lambda e: self.run(self.regrow))
        self.brush = tk.Scale(box, from_=1, to=60, orient="horizontal", label="Bán kính cọ (px)")
        self.brush.set(5)
        self.brush.pack(fill="x")

        box = group("Xóa vật thể")
        button(box, "Xóa vật thể", lambda: self.run(self.remove))
        button(box, "Điền lại vùng đã khoanh", lambda: self.run(self.repair))
        button(box, "Dùng kết quả để xử lý tiếp", self.accept)
        button(box, "Bỏ chọn", self.clear_selection)

        box = group("Module của nhóm")
        button(box, "Tiền xử lý + Histogram", lambda: self.run(self.plugin, "tien_xu_ly"))
        button(box, "Khôi phục ảnh cũ", lambda: self.run(self.plugin, "phuc_che"))

        box = group("Lịch sử")
        button(box, "Hoàn tác", self.undo)
        button(box, "Khôi phục ảnh gốc", self.reset)

        self.status = tk.Label(self.root, text="Bấm 'Mở ảnh' để bắt đầu.", anchor="w", padx=8)
        self.status.pack(side="bottom", fill="x")
        area = tk.Frame(self.root)
        area.pack(side="right", fill="both", expand=True)
        area.rowconfigure(1, weight=1)
        self.canvases = []
        for i, title in enumerate(("Ảnh đang xử lý", "Kết quả")):
            area.columnconfigure(i, weight=1, uniform="view")
            tk.Label(area, text=title, font=("Segoe UI", 11, "bold")).grid(row=0, column=i)
            canvas = tk.Canvas(area, bg="#263241", highlightthickness=0)
            canvas.grid(row=1, column=i, sticky="nsew", padx=3, pady=3)
            canvas.bind("<Configure>", lambda e: self.refresh())
            canvas.bind("<Button-1>", self.press)
            canvas.bind("<B1-Motion>", self.drag)
            canvas.bind("<Button-3>", self.add_seed)
            self.canvases.append(canvas)

    def run(self, action, *args):
        """Chạy một thao tác, hiện con trỏ chờ và báo lỗi nếu có."""
        if self.image is None:
            return self.say("Hãy mở ảnh trước.")
        self.root.config(cursor="watch")
        self.root.update()
        try:
            action(*args)
        except Exception as error:
            messagebox.showerror("Lỗi", str(error))
        finally:
            self.root.config(cursor="")
        self.refresh()

    def say(self, text):
        self.status.config(text=text)

    # ---------- Ảnh và trạng thái ----------
    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return
        try:
            image = xvt.read_image(path)
        except Exception as error:
            return messagebox.showerror("Lỗi mở ảnh", str(error))
        self.original = image
        self.history.clear()
        self.set_image(image)
        self.say("Trái: chọn vật | Phải: thêm điểm | Shift + trái: loại nền bị chọn nhầm.")

    def set_image(self, image):
        self.image, self.levels = image, xvt.pixel_levels(image)
        self.model = self.result = self.area = None
        self.clear_selection()

    def clear_selection(self):
        if self.image is None:
            return
        shape = self.image.shape[:2]
        self.seeds, self.background, self.last = [], [], None
        self.grown = np.zeros(shape, dtype=bool)
        self.edits = np.zeros(shape, dtype=np.int32)  # 1: tô, -1: tẩy
        self.rects.clear()
        self.refresh()

    def mask(self):
        return (self.edits == 1) | (self.grown & (self.edits == 0))

    def remember(self):
        self.history.append((self.image, self.result, self.area, self.grown.copy(), self.edits.copy()))
        del self.history[:-10]

    def undo(self):
        if not self.history:
            return self.say("Không còn gì để hoàn tác.")
        image, result, area, grown, edits = self.history.pop()
        self.set_image(image)
        self.result, self.area, self.grown, self.edits = result, area, grown, edits
        self.refresh()

    def reset(self):
        if self.original is not None:
            self.remember()
            self.set_image(self.original)

    def accept(self):
        if self.image is None or self.result is None:
            return self.say("Chưa có kết quả.")
        self.remember()
        self.set_image(self.result)

    def save_image(self):
        if self.image is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[
            ("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")])
        if path:
            data = self.image if self.result is None else self.result
            try:
                Image.fromarray(self.to_uint8(data)).save(path)
                self.say(f"Đã lưu {path}")
            except (OSError, ValueError) as error:
                messagebox.showerror("Lỗi lưu ảnh", str(error))

    # ---------- Hiển thị ----------
    @staticmethod
    def to_uint8(image):
        return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)

    def refresh(self):
        if self.image is None:
            return
        for i, (canvas, image) in enumerate(zip(self.canvases, (self.image, self.result))):
            canvas.delete("all")
            if image is None:
                self.views.pop(canvas, None)
                continue
            h, w = image.shape[:2]
            cw, ch = max(canvas.winfo_width(), 50), max(canvas.winfo_height(), 50)
            scale = min(cw / w, ch / h)
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            x0, y0 = (cw - nw) // 2, (ch - nh) // 2
            shown = np.array(Image.fromarray(self.to_uint8(image)).convert("RGB").resize((nw, nh)))
            if i == 0:  # Phủ màu đỏ lên vùng đang chọn
                ys = np.arange(nh) * h // nh
                xs = np.arange(nw) * w // nw
                small = self.mask()[ys][:, xs]
                shown[small] = (0.5 * shown[small] + [127, 20, 15]).astype(np.uint8)
            photo = ImageTk.PhotoImage(Image.fromarray(shown))
            canvas.create_image(x0, y0, image=photo, anchor="nw")
            self.views[canvas] = (photo, x0, y0, nw / w, nh / h)
            if canvas in self.rects:
                (a, b), (c, d) = self.rects[canvas]
                canvas.create_rectangle(x0 + b * nw / w, y0 + a * nh / h, x0 + d * nw / w,
                                        y0 + c * nh / h, outline="lime", width=2)

    def position(self, event, clamp=False):
        """Đổi tọa độ chuột trên canvas sang (hàng, cột) của ảnh."""
        if event.widget not in self.views:
            return None
        _, x0, y0, sx, sy = self.views[event.widget]
        y, x = int((event.y - y0) // sy), int((event.x - x0) // sx)
        h, w = self.image.shape[:2]
        if clamp:
            return min(max(y, 0), h - 1), min(max(x, 0), w - 1)
        return (y, x) if 0 <= y < h and 0 <= x < w else None

    # ---------- Chuột ----------
    def press(self, event):
        pos, tool = self.position(event), self.tool.get()
        if pos is None:
            return
        self.last = pos
        if tool == "rect":
            self.rects[event.widget] = (pos, pos)
        elif event.widget is not self.canvases[0]:
            return
        elif tool in ("paint", "erase"):
            self.paint(pos)
        elif event.state & 0x0001:  # Giữ Shift
            if self.seeds and tool == "subject":
                self.background.append(pos)
                self.run(self.split)
        else:
            self.seeds, self.background = [pos], []
            self.edits.fill(0)
            self.run(self.regrow)

    def add_seed(self, event):
        pos = self.position(event)
        if pos and event.widget is self.canvases[0] and self.tool.get() in ("subject", "region"):
            self.seeds.append(pos)
            self.run(self.regrow)

    def drag(self, event):
        tool = self.tool.get()
        if tool == "rect" and event.widget in self.rects:
            start = self.rects[event.widget][0]
            self.rects[event.widget] = (start, self.position(event, clamp=True))
            self.refresh()
        elif tool in ("paint", "erase") and event.widget is self.canvases[0]:
            pos = self.position(event)
            if pos and self.last:
                self.paint(pos)

    def paint(self, pos):
        value = 1 if self.tool.get() == "paint" else -1
        xvt.brush_stroke(self.edits, self.last, pos, self.brush.get(), value)
        self.last = pos
        self.refresh()

    # ---------- Nối với Xoa_vat_the.py ----------
    def change_tool(self):
        tool = self.tool.get()
        if tool in ("subject", "region"):
            self.level.config(label="Độ lan" if tool == "subject" else "Độ chênh")
            self.level.set(128 if tool == "subject" else 15)
            self.clear_selection()
        elif tool == "rect":
            self.say("Khoanh vùng cần sửa bên PHẢI và vùng nền mẫu bên TRÁI, rồi bấm 'Điền lại'.")

    def regrow(self):
        if not self.seeds:
            return
        if self.tool.get() == "region":
            self.grown = np.zeros(self.image.shape[:2], dtype=bool)
            for seed in self.seeds:
                self.grown |= xvt.region_growing(self.levels, seed, self.level.get())
        else:
            if self.model is None:
                self.model = xvt.subject_map(self.levels)
                _, score, t = self.model
                if np.median(score) < 0.2 * t:  # Giống code gốc: giữ viền nhạt trên nền đều
                    self.level.set(128 + round(0.45 * t))
            self.base = xvt.subject_mask(self.levels, self.model, self.seeds, self.level.get())
            self.split()

    def split(self):
        labels = xvt.split_labels(self.base, self.model[0], self.seeds, [], self.background)
        self.grown = labels == 1

    def remove(self):
        mask = self.mask()
        if not mask.any() or mask.all():
            return self.say("Hãy chọn vùng có cả vật thể và nền.")
        self.remember()
        self.result, self.area = xvt.restore_background(self.image, mask, np.zeros_like(mask))
        self.say("Đã xóa. Chưa đẹp thì dùng 'Khoanh vùng để sửa lại'.")

    def repair(self):
        if self.area is None or any(c not in self.rects for c in self.canvases):
            return self.say("Cần xóa vật thể trước, rồi khoanh cả hai bên.")
        boxes = []
        for canvas in (self.canvases[1], self.canvases[0]):  # đích, nguồn
            lo, hi = np.sort(np.array(self.rects[canvas]), axis=0)
            boxes.append((slice(lo[0], hi[0] + 1), slice(lo[1], hi[1] + 1)))
        keep, _ = xvt.protect_neighbors(self.image, self.mask(), np.zeros_like(self.area))
        updated, _ = xvt.fill_part(self.result, self.area, *boxes, keep=keep)
        self.remember()
        self.result = updated
        self.rects.clear()

    # ---------- Module của các bạn khác ----------
    def plugin(self, name):
        """Mỗi module cần hàm xu_ly(image) -> image (float, giá trị 0..1)."""
        if not (FOLDER / f"{name}.py").exists():
            return self.say(f"Chưa có file {name}.py trong thư mục.")
        source = self.image if self.result is None else self.result
        output = importlib.import_module(name).xu_ly(source.copy())
        self.remember()
        self.result, self.area = output, None


if __name__ == "__main__":
    window = tk.Tk()
    App(window)
    window.mainloop()
