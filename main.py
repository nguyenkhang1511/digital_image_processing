"""Xưởng Ảnh. Chạy python main.py."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk

import xoa_vat_the
from editor_theme import ACCENT, BG, MUTED, install_theme
from ui_layout import RESTORE_LEGEND, build
from chapters_6_7 import LABEL_NAMES, lbph, predict, train_linear_svm
from restoration import (
    Settings, automatic_repair_masks, clean_dots, donor_bounds, find_scratches, frequency_views,
    grow_region, refine_spots, restore, scan_wear, suggest_donor,
)


IMAGE_TYPES = [("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff *.pgm"), ("Tất cả tệp", "*.*")]
DEFAULTS = Settings()


def read_image(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if "A" in image.getbands() or "transparency" in image.info:
            background = Image.new("RGBA", image.size, "white")
            image = Image.alpha_composite(background, image.convert("RGBA"))
        return np.array(image.convert("RGB"))


class RemovalEditor:
    """Điều khiển hai khung ảnh của tab Xóa vật thể."""

    BRUSHES = {"Cọ tô": "paint", "Cọ tẩy": "erase"}

    def __init__(self, app):
        self.app = app
        self.tool = tk.StringVar(value="Chủ thể")
        self.hint = tk.StringVar()
        self.amount_title = tk.StringVar(value="Độ lan")
        self.radius_title = tk.StringVar(value="Bán kính cọ (px)")
        self.amount = tk.IntVar(value=128)
        self.radius = tk.IntVar(value=5)
        self.pending = self.selection = self.repair = None
        self.anchor = self.last = None
        self.boxes = {}
        self.stage = "select"
        self.amount.trace_add("write", self.schedule_growth)

    def reset(self):
        self.cancel_growth()
        self.selection = self.repair = self.anchor = self.last = None
        self.boxes.clear()
        self.stage = "select"
        self.tool.set("Chủ thể")
        self.radius.set(5)
        self.amount.set(128)
        if self.app.mode == "object": self.show()

    def show(self):
        app = self.app
        if app.base is not None and self.selection is None:
            self.selection = xoa_vat_the.Selection(app.base)
            self.selection.prepare()
            self.amount.set(self.selection.expansion)
        for key, section in self.sections.items():
            if key == self.stage: section.pack(fill="x")
            else: section.pack_forget()
        app.side_scroll.yview_moveto(0)
        app.comparison(self.stage == "done")
        if self.stage == "select":
            app.legend.configure(text="Đỏ · vật cần xóa     Màu khác · nhãn được giữ")
            app.headers[0].configure(text="Ảnh gốc · chọn vật thể")
            app.headers[2].configure(text="Nhãn tách nền")
            app.apply_button.configure(text="Xác nhận và xóa", command=self.remove)
            self.change_tool()
            app.notice("Chọn vật thể trên ảnh bên trái." if app.base is not None else "Mở ảnh để bắt đầu.")
        elif self.stage == "repair":
            app.legend.configure(text="Vàng · nền mẫu     Xanh · phần muốn sửa")
            app.headers[0].configure(text="Ảnh gốc · khoanh nền mẫu")
            app.headers[2].configure(text="Kết quả · khoanh phần cần sửa")
            app.apply_button.configure(text="Hoàn tất", command=self.finish)
            app.notice("Đã ghép nền. Bấm Hoàn tất hoặc khoanh hai vùng để chỉnh.")
        else:
            app.legend.configure(text="So sánh với ảnh gốc và mặt nạ đã xác nhận")
            app.headers[0].configure(text="Ảnh gốc")
            app.headers[2].configure(text="Ảnh sau khôi phục")
            app.apply_button.configure(text="Lưu kết quả", command=app.save_result)
            app.notice("Đã hoàn tất. Có thể lưu ảnh hoặc quay lại chỉnh nền.")
        app.schedule_render()

    def clear(self):
        if not self.app.need_image(): return
        self.cancel_growth()
        self.selection.clear()
        self.boxes.clear()
        self.tool.set("Chủ thể")
        self.amount.set(self.selection.expansion)
        self.app.invalidate("Đã xóa các điểm, mặt nạ và vùng nguồn.")

    def change_tool(self, *_):
        tool, sel = self.tool.get(), self.selection
        if tool == "Chủ thể":
            self.hint.set("Trái chọn · Phải thêm điểm\nShift + trái loại nền · Ctrl + trái tách nhãn\nBấm vùng màu để chọn nhãn cần xóa.")
        elif tool == "Seed":
            self.hint.set("Bấm trái để chọn theo màu. Bấm phải để thêm điểm vào vùng chọn.")
        else:
            self.hint.set("Giữ và kéo chuột trái để chỉnh vùng chọn.")
            return
        automatic = tool == "Chủ thể"
        self.amount_title.set("Độ lan" if automatic else "Độ chênh")
        if sel is not None and sel.automatic != automatic:
            value = sel.expansion if automatic else 15
            self.amount.set(value)
            self.cancel_growth()
            sel.switch(automatic, value)
            self.app.schedule_render()

    def cancel_growth(self):
        if self.pending is not None:
            self.app.after_cancel(self.pending)
            self.pending = None

    def schedule_growth(self, *_):
        self.cancel_growth()
        if self.selection is not None and self.selection.seeds and self.stage == "select":
            self.pending = self.app.after(110, self.refresh)

    def refresh(self):
        if self.pending is None: return
        self.cancel_growth()
        self.selection.regrow(self.amount.get())
        self.app.schedule_render()

    def press(self, event):
        if self.app.mode != "object" or self.stage == "done": return
        point = self.app.point(event)
        if point is None: return
        left = event.widget is self.app.left
        if self.stage == "select" and not left: return
        self.refresh()
        self.app.show_masks.set(True)
        tool = self.tool.get()
        if self.stage == "repair":
            if event.num != 1: return
            self.anchor = point
            self.drag(event)
        elif tool in self.BRUSHES:
            if event.num == 1:
                self.last = point
                self.drag(event)
        else:
            if event.num == 3: action = "add"
            elif event.state & 0x0001: action = "exclude"
            elif event.state & 0x0004: action = "split"
            else: action = "select"
            try:
                self.selection.select(point[::-1], action, self.amount.get())
                self.app.schedule_render()
                self.app.notice("Kiểm tra vùng đỏ trước khi xác nhận.")
            except ValueError as exc:
                self.app.notice(str(exc))

    def drag(self, event):
        if self.anchor is None and self.last is None: return
        point = self.app.point(event, clamp=True)
        if point is None: return
        if self.anchor is not None:
            x, y = self.anchor
            self.boxes[event.widget] = (min(x, point[0]), min(y, point[1]),
                                        max(x, point[0])+1, max(y, point[1])+1)
            self.draw_box(event.widget)
        elif self.last is not None:
            tool = self.BRUSHES[self.tool.get()]
            radius = self.radius.get()
            self.selection.paint(self.last[::-1], point[::-1], radius, tool)
            # Khi kéo chỉ vẽ đường cọ. Lúc thả mới tính lại viền và nhãn toàn ảnh.
            x, y, sw, sh, w, h = event.widget.placement
            color = {"paint": "#ff635e", "erase": "#edf2f5"}[tool]
            event.widget.create_line(x + self.last[0]*sw/w, y + self.last[1]*sh/h,
                                     x + point[0]*sw/w, y + point[1]*sh/h,
                                     fill=color, width=max(1, 2*radius*sw/w), capstyle="round", stipple="gray50")
            self.last = point

    def release(self):
        if self.anchor is not None or self.last is not None:
            self.anchor = self.last = None
            self.app.schedule_render()

    def clear_boxes(self):
        self.boxes.clear()
        self.app.schedule_render()
        self.app.notice("Đã bỏ khung chọn.")

    def box(self, canvas):
        if canvas not in self.boxes: return None
        x0, y0, x1, y1 = self.boxes[canvas]
        if canvas is self.app.left and min(x1-x0, y1-y0) < 3:
            raise ValueError("Khung nền mẫu cần rộng và cao ít nhất 3 pixel.")
        return np.s_[y0:y1, x0:x1]

    def remove(self):
        if not self.app.need_image(): return
        self.refresh()
        self.app.notice("Đang tìm và ghép nền…")
        self.app.configure(cursor="watch")
        self.app.update_idletasks()
        try:
            self.repair = xoa_vat_the.Repair(self.selection)
            self.app.result = xoa_vat_the.pixel_levels(self.repair.image)
            self.resume()
        except (ValueError, ArithmeticError) as exc:
            self.app.notice(str(exc))
        finally:
            self.app.configure(cursor="")

    def fill(self):
        try:
            target, source = self.box(self.app.right), self.box(self.app.left)
            if target is None or source is None:
                raise ValueError("Khoanh nền mẫu bên trái và phần cần sửa bên phải.")
            self.repair.fill(target, source)
            self.app.result = xoa_vat_the.pixel_levels(self.repair.image)
            self.clear_boxes()
            self.app.notice("Đã điền phần vừa chọn. Có thể khoanh tiếp hoặc bấm Hoàn tất.")
        except (ValueError, ArithmeticError) as exc:
            self.app.notice(str(exc))

    def undo_fill(self):
        if not self.repair.history:
            self.app.notice("Chưa có phần điền thủ công để lùi.")
            return
        self.repair.undo()
        self.app.result = xoa_vat_the.pixel_levels(self.repair.image)
        self.clear_boxes()
        self.app.notice("Đã lùi một phần.")

    def resume(self):
        self.boxes.clear()
        self.stage = "repair"
        self.show()

    def finish(self):
        self.boxes.clear()
        self.stage = "done"
        self.show()

    def cancel(self):
        self.boxes.clear()
        self.stage = "select"
        self.repair = self.app.result = None
        self.show()
        self.app.notice("Đã trở lại mặt nạ trước khi xóa.")

    def save_sticker(self):
        if not self.app.need_image(): return
        self.refresh()
        mask, _ = self.selection.masks()
        if not mask.any() or mask.all():
            self.app.notice("Hãy chọn vùng có cả vật thể và nền.")
            return
        path = filedialog.asksaveasfilename(parent=self.app, title="Lưu nhãn", defaultextension=".png",
                                           filetypes=[("PNG", "*.png")])
        if path:
            try:
                rgba = xoa_vat_the.sticker(self.selection.image, mask)
                Image.fromarray(xoa_vat_the.pixel_levels(rgba)).save(path, format="PNG")
                self.app.notice(f"Đã lưu nhãn {Path(path).name}.")
            except OSError as exc:
                self.app.notice(str(exc))

    def draw_box(self, canvas):
        canvas.delete("box")
        if canvas not in self.boxes or not canvas.placement: return
        x, y, sw, sh, w, h = canvas.placement
        x0, y0, x1, y1 = self.boxes[canvas]
        canvas.create_rectangle(x + x0*sw/w, y + y0*sh/h, x + x1*sw/w, y + y1*sh/h,
                                outline="#ffe35d" if canvas is self.app.left else ACCENT, width=2, tags="box")

    def draw_points(self):
        canvas, sel = self.app.left, self.selection
        x, y, sw, sh, w, h = canvas.placement
        for points, mark, color in ((sel.seeds, "+", "#ffe35d"), (sel.background, "×", "#56e2ff"),
                                    (sel.markers, "+", "#79ff95")):
            for row, col in points:
                canvas.create_text(x + (col+.5)*sw/w, y + (row+.5)*sh/h,
                                   text=mark, fill=color, font=("Segoe UI", 15, "bold"))

    def render(self):
        app, sel = self.app, self.selection
        if self.stage == "done":
            app.draw(app.left, app.base)
            app.draw(app.middle, self.repair.mask.astype(np.uint8)*255)
            app.draw(app.right, app.result)
            return
        selected, keep = sel.masks()
        left = app.base
        counts = None
        if app.show_masks.get():
            left = left.copy()
            if selected.any():
                counts = xoa_vat_the.box_sum(np.pad(selected, 1), 3)
                left[selected] = .6*left[selected] + .4*np.array([255, 40, 30])
                left[selected & (counts < 9)] = 255
            if keep.any():
                colors = np.array([[35,135,255], [42,215,136], [171,102,255], [240,181,32]])
                ids = np.where(sel.edits[keep], sel.edits[keep], sel.grown[keep])
                left[keep] = .5*left[keep] + .5*colors[(ids-1) % len(colors)]
        app.draw(app.left, left)
        if self.stage == "repair":
            self.draw_box(app.left)
            app.draw(app.right, app.result)
            self.draw_box(app.right)
            return
        if app.show_masks.get(): self.draw_points()
        app.headers[0].configure(text=f"Ảnh gốc · mặt nạ {selected.mean():.1%}")
        title = "Nhãn tách nền"
        if sel.markers: title = f"Nhãn {sel.active}/{1+len(sel.markers)} · bấm vùng màu để đổi"
        if selected.any():
            cutout = xoa_vat_the.sticker(sel.image, selected, counts)
            app.draw(app.right, xoa_vat_the.pixel_levels(cutout))
        else:
            app.empty_view(app.right, "Chọn vật thể trên ảnh bên trái")
        app.headers[2].configure(text=title)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Xưởng Ảnh — Phục chế & Xóa vật thể")
        install_theme(self)
        self.geometry("1320x780")
        self.minsize(950, 660)
        self.mode = "restore"
        self.preview_by_mode = {"restore": None, "object": None}
        self.original = self.base = None
        self.manual = self.protected = self.directions = self.auto_flakes = self.auto_cracks = None
        self.donor = self.last_point = None
        self.wear_sample = self.scan_area = None
        self.redraw_id = None
        self.status = tk.StringVar(value="Mở ảnh để bắt đầu.")
        self.tool = tk.StringVar(value="Cọ vùng hỏng")
        self.show_masks = tk.BooleanVar(value=True)
        self.rectangle_start = self.rectangle = None
        self.tool_note = tk.StringVar(value="Mở ảnh để bắt đầu.")
        self.dots_enabled = tk.BooleanVar(value=True)
        self.dot_threshold = tk.IntVar(value=DEFAULTS.dot_threshold)
        self.scratch_threshold = tk.IntVar(value=DEFAULTS.scratch_threshold)
        self.brush = tk.IntVar(value=7)
        self.tolerance = tk.IntVar(value=22)
        self.wear_polarity = tk.StringVar(value="Vết sáng")
        self.gamma = tk.StringVar(value=str(DEFAULTS.gamma))
        self.histogram = tk.StringVar(value=str(DEFAULTS.histogram))
        self.sharpen = tk.StringVar(value=str(DEFAULTS.sharpen))
        self.removal = RemovalEditor(self)
        build(self)
        for variable in (self.gamma, self.histogram, self.sharpen):
            variable.trace_add("write", self.settings_changed)
        for variable in (self.dots_enabled, self.dot_threshold):
            variable.trace_add("write", self.dot_settings_changed)
        self.scratch_threshold.trace_add("write", self.scratch_changed)

    @staticmethod
    def control(parent, title, variable, low, high, step, editable=False):
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=title, style="Panel.TLabel").pack(side="left")
        field = ttk.Spinbox(row, textvariable=variable, from_=low, to=high, increment=step,
                            width=7, state="normal" if editable else "readonly", justify="right")
        if editable:
            field.configure(format="%.2f")

            def normalize_decimal(_event):
                # Bộ xử lý mũi tên của Tk cần dấu chấm, ô nhập chấp nhận cả hai.
                value = variable.get()
                if "," in value:
                    variable.set(value.replace(",", "."))

            field.bind("<ButtonPress-1>", lambda e: normalize_decimal(e)
                       if field.identify(e.x, e.y).endswith(("uparrow", "downarrow")) else None)
            field.bind("<Up>", normalize_decimal)
            field.bind("<Down>", normalize_decimal)
        field.pack(side="right")

    @property
    def result(self):
        return self.preview_by_mode[self.mode]

    @result.setter
    def result(self, image):
        self.preview_by_mode[self.mode] = image

    def settings(self, tone=True):
        values = [DEFAULTS.gamma, DEFAULTS.histogram, DEFAULTS.sharpen]
        if tone:
            for i, (label, variable, low, high) in enumerate((
                ("Gamma", self.gamma, .45, 2.0), ("Cân bằng histogram", self.histogram, 0, .55),
                ("Unsharp Masking", self.sharpen, 0, .7),
            )):
                try:
                    value = float(variable.get().strip().replace(",", "."))
                except ValueError:
                    raise ValueError(f"{label}: nhập một số từ {low:g} đến {high:g}.") from None
                if not low <= value <= high:
                    raise ValueError(f"{label}: nhập một số từ {low:g} đến {high:g}.")
                values[i] = value
        return Settings(self.dot_threshold.get() if self.dots_enabled.get() else 0,
                        self.scratch_threshold.get(), *values)

    def scroll_controls(self, event):
        x, y = self.side_scroll.winfo_rootx(), self.side_scroll.winfo_rooty()
        if (x <= event.x_root < x + self.side_scroll.winfo_width()
                and y <= event.y_root < y + self.side_scroll.winfo_height()):
            self.side_scroll.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def notice(self, text):
        self.tool_note.set(text)
        if self.mode == "object" and self.base is not None:
            h, w = self.base.shape[:2]
            stage = {"select": "Chọn vật thể", "repair": "Chỉnh nền", "done": "Kết quả"}[self.removal.stage]
            self.status.set(f"{w} × {h} px   ·   {stage}")
        else:
            self.status.set(text)

    def comparison(self, visible):
        if visible:
            self.panes.columnconfigure(1, weight=1, uniform="view")
            self.headers[1].grid()
            self.middle.grid()
            self.mask_toggle.pack_forget()
        else:
            self.headers[1].grid_remove()
            self.middle.grid_remove()
            self.panes.columnconfigure(1, weight=0, uniform="")
            if not self.mask_toggle.winfo_manager():
                self.mask_toggle.pack(side="left", before=self.legend)

    def set_mode(self, mode):
        if mode == self.mode:
            return
        self.last_point = self.rectangle_start = self.rectangle = None
        self.removal.release()
        self.removal.refresh()
        self.mode = mode
        for key, button in self.mode_buttons.items():
            button.configure(style="Selected.Tab.TButton" if key == mode else "Tab.TButton")
        if mode == "object":
            self.restore_panel.grid_remove()
            self.object_panel.grid()
            self.auto_button.pack_forget()
            self.removal.show()
        else:
            self.comparison(False)
            self.headers[0].configure(text="Ảnh đầu vào")
            self.headers[2].configure(text="Kết quả")
            self.object_panel.grid_remove()
            self.restore_panel.grid()
            self.apply_button.configure(text="Áp dụng phục chế", command=self.apply)
            self.auto_button.pack(fill="x", pady=(5, 0), before=self.notice_label)
            self.legend.configure(text=RESTORE_LEGEND)
            self.notice("Chọn công cụ hoặc bấm Tự động phục chế.")
        self.side_scroll.yview_moveto(0)
        self.schedule_render()

    def settings_changed(self, *_):
        if self.mode == "restore" and self.base is not None and self.result is not None:
            self.invalidate("Thông số đã đổi. Bấm Áp dụng phục chế để cập nhật.")

    def scratch_changed(self, *_):
        if self.directions is not None:
            self.clear_scratches()
            self.status.set("Ngưỡng vết xước đã đổi. Bấm Tìm vết xước để xem lại.")

    def dot_settings_changed(self, *_):
        if self.directions is not None:
            self.clear_scratches()
            self.status.set("Lọc chấm đã đổi. Bấm Tìm vết xước để cập nhật mặt nạ.")
        else:
            self.settings_changed()

    def invalidate(self, message=None):
        self.result = None
        if message:
            self.notice(message)
        self.schedule_render()

    def need_image(self):
        if self.base is None:
            self.notice("Hãy mở ảnh trước.")
            return False
        return True

    def initialize_masks(self):
        shape = self.base.shape[:2]
        self.manual = np.zeros(shape, dtype=bool)
        self.protected = np.zeros(shape, dtype=bool)
        self.auto_flakes = np.zeros(shape, dtype=bool)
        self.auto_cracks = np.zeros(shape, dtype=bool)
        self.directions = self.donor = None
        self.wear_sample = self.scan_area = None
        self.rectangle_start = self.rectangle = None

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=IMAGE_TYPES)
        if not path:
            return
        try:
            self.original = read_image(path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Không mở được ảnh", str(exc), parent=self)
            return
        self.base = self.original
        self.preview_by_mode = {"restore": None, "object": None}
        self.initialize_masks()
        self.removal.reset()
        h, w = self.base.shape[:2]
        self.invalidate(f"{Path(path).name} · {w}×{h} px")
        if self.mode == "object":
            self.tool_note.set("Chọn vật thể trên ảnh bên trái.")
            self.status.set(f"{Path(path).name} · {w}×{h} px")

    def save_result(self):
        if self.result is None:
            self.notice("Hãy chạy công cụ xử lý trước khi lưu kết quả.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path:
            try:
                Image.fromarray(self.result).save(path)
                self.status.set(f"Đã lưu {Path(path).name}.")
            except OSError as exc:
                messagebox.showerror("Không lưu được ảnh", str(exc), parent=self)

    def undo(self):
        if self.mode == "object" and self.removal.repair is not None:
            if self.removal.repair.history:
                self.removal.resume()
                self.removal.undo_fill()
            else:
                self.removal.cancel()
        elif self.result is not None:
            self.invalidate("Đã bỏ kết quả xem trước. Bạn có thể sửa vùng chọn rồi áp dụng lại.")
        else:
            self.notice("Chưa có thay đổi ảnh để hoàn tác.")

    def reset(self):
        if not self.need_image():
            return
        self.base = self.original
        self.preview_by_mode = {"restore": None, "object": None}
        self.initialize_masks()
        self.removal.reset()
        self.invalidate("Đã về ảnh gốc.")

    def clear_marks(self):
        if self.need_image():
            self.initialize_masks()
            self.invalidate("Đã xóa mặt nạ và mảng nguồn.")

    def clear_donor(self):
        if self.donor is not None:
            self.donor = None
            self.invalidate("Đã bỏ mảng nguồn. Bấm Áp dụng để nội suy vùng khoanh từ biên.")

    def clear_scratches(self):
        if self.directions is not None or (self.auto_cracks is not None and self.auto_cracks.any()):
            self.directions = None
            self.auto_cracks.fill(False)
            self.invalidate("Đã bỏ mặt nạ vết xước tự động.")

    def load_mask(self):
        if not self.need_image():
            return
        path = filedialog.askopenfilename(filetypes=IMAGE_TYPES)
        if not path:
            return
        try:
            with Image.open(path) as image:
                mask = np.asarray(image.convert("L")) > 127
            if mask.shape != self.base.shape[:2]:
                raise ValueError("Ảnh mặt nạ phải cùng kích thước với ảnh đã mở.")
            self.manual |= mask
            self.donor = None
            self.scan_area = None
            self.invalidate("Đã nhập mặt nạ. Vùng trắng được thêm vào vùng cần sửa.")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Không nhập được mặt nạ", str(exc), parent=self)

    def detect(self):
        if not self.need_image():
            return
        settings = self.settings(tone=False)
        self.status.set("Đang tìm các vệt sáng và tối mảnh…")
        self.update_idletasks()
        self.auto_cracks.fill(False)
        excluded = self.protected | self.manual | self.auto_flakes
        clean, _ = clean_dots(self.base, settings.dot_threshold, excluded)
        self.directions = find_scratches(clean, settings.scratch_threshold, excluded)
        count = np.count_nonzero(self.directions.any(axis=0))
        self.show_masks.set(True)
        self.invalidate(f"Đề xuất {count:,} px xước. Dùng cọ Bảo vệ chi tiết hoặc Bỏ xước nếu có vùng nhận nhầm.")

    def find_source(self):
        if not self.need_image():
            return
        mask = self.manual & ~self.protected
        if not mask.any():
            self.select_region_help("Gợi ý nguồn LBPH")
            return
        excluded = mask | ((self.auto_flakes | self.auto_cracks) & ~self.protected)
        if self.directions is not None:
            excluded |= self.directions.any(axis=0) & ~self.protected
        try:
            self.configure(cursor="watch")
            self.status.set("Đang so màu và kết cấu các mảng nguồn…")
            self.update_idletasks()
            self.donor = suggest_donor(self.base, mask, excluded)
            self.show_masks.set(True)
            self.result = None
            self.apply()
            if self.result is not None:
                self.notice("Khung vàng là mảng nguồn LBPH. Kết quả xem trước nằm bên phải.")
        except (ValueError, cv2.error) as exc:
            self.notice(f"Chưa tìm được nguồn. {exc}")
        finally:
            self.configure(cursor="")

    def select_region_help(self, action):
        self.tool.set("Khoanh chữ nhật")
        self.notice(f"Kéo một khung quanh vùng hỏng bên trái, rồi bấm {action} lại.")

    def refine(self, polarity):
        if not self.need_image():
            return
        try:
            refined = refine_spots(self.base, self.manual & ~self.protected, polarity, self.scratch_threshold.get())
        except ValueError as exc:
            self.status.set(str(exc))
            return
        if not refined.any():
            self.status.set("Không thấy mảng đạt ngưỡng. Vùng khoanh vẫn được giữ để bạn chỉnh tiếp.")
            return
        self.manual = refined
        self.donor = None
        self.scan_area = None
        self.invalidate(f"Đã thu hẹp mặt nạ còn {refined.sum():,} px.")

    def clear_wear_sample(self):
        if self.wear_sample is not None:
            self.wear_sample = None
            self.status.set("Đã bỏ mẫu màu. Có thể quét lại vùng hư nặng theo độ sáng.")
            self.schedule_render()

    def scan_damage(self):
        if not self.need_image():
            return
        selected = self.manual if self.scan_area is None else self.scan_area
        if not (selected & ~self.protected).any():
            self.select_region_help("Quét vùng hư nặng")
            return
        mode = self.wear_polarity.get()
        polarities = ("bright", "dark") if mode in ("Cả hai", "Nứt mảnh") else ("bright",)
        if mode == "Vết tối":
            polarities = ("dark",)
        threshold = self.scratch_threshold.get()
        proposed = np.zeros_like(self.manual)
        self.notice("Đang dò đường nứt và mảng bong trong vùng khoanh…")
        self.configure(cursor="watch")
        self.update_idletasks()
        try:
            for polarity in polarities:
                proposed |= scan_wear(self.base, selected, self.protected, polarity, threshold,
                                      self.wear_sample, thin_only=mode == "Nứt mảnh")
        except (ValueError, cv2.error) as exc:
            self.notice(str(exc))
            return
        finally:
            self.configure(cursor="")
        if not proposed.any():
            self.notice("Chưa tìm thấy vết. Hạ ngưỡng, đổi loại vết hoặc bỏ mẫu màu rồi quét lại.")
            return
        self.scan_area = selected.copy()
        self.manual = proposed
        self.donor = None
        self.show_masks.set(True)
        self.result = None
        self.apply()
        if self.result is not None:
            self.notice(f"Đã quét {proposed.sum():,} pixel. Kiểm tra vùng đỏ và ảnh xem trước.")

    def apply_automatic(self):
        if not self.need_image():
            return
        try:
            self.settings()
        except ValueError as exc:
            self.notice(str(exc))
            return
        if not self.dots_enabled.get():
            self.dots_enabled.set(True)
        self.status.set("Đang tự phát hiện chấm nhiễu, vết xước và mảng bong…")
        self.update_idletasks()
        try:
            preserve_source = self.protected.copy()
            if self.donor is not None:
                x0, y0, x1, y1 = donor_bounds(self.manual & ~self.protected, self.donor)
                preserve_source[y0:y1, x0:x1] = True
            self.directions, self.auto_flakes, self.auto_cracks = automatic_repair_masks(
                self.base, self.settings(), self.manual, preserve_source,
            )
        except (ValueError, cv2.error) as exc:
            self.status.set(f"Không thể tự động phục chế. {exc}")
            return
        self.show_masks.set(True)
        self.apply(automatic=True)

    def apply(self, automatic=False):
        if not self.need_image():
            return
        self.status.set("Đang phục chế…")
        self.update_idletasks()
        try:
            self.result, dots, lines, regions = restore(
                self.base, self.settings(), self.manual, self.protected, self.directions, self.donor,
                auto_flakes=self.auto_flakes, auto_cracks=self.auto_cracks,
            )
        except (ValueError, cv2.error) as exc:
            self.notice(f"Không thể áp dụng. {exc}")
            return
        manual_count = np.count_nonzero(regions & self.manual)
        flakes_count = int(regions.sum()) - manual_count
        count = f"{dots.sum():,} px chấm · {lines.sum():,} px xước · {flakes_count:,} px bong · {manual_count:,} px khoanh"
        headline = "Đã tự động phục chế" if automatic else "Đã áp dụng"
        if automatic and self.auto_cracks.any():
            headline = "Đã tự động sửa mạng nứt"
        if np.array_equal(self.result, self.base):
            headline = "Ảnh chưa thay đổi"
        self.status.set(f"{headline} · {count}")
        self.tool_note.set(headline + ".")
        self.schedule_render()

    def point(self, event, clamp=False):
        placement = getattr(event.widget, "placement", None)
        if self.base is None or not placement: return None
        x, y, shown_w, shown_h, w, h = placement
        dx, dy = event.x - x, event.y - y
        if clamp:
            dx, dy = min(shown_w-1, max(0, dx)), min(shown_h-1, max(0, dy))
        if 0 <= dx < shown_w and 0 <= dy < shown_h:
            return int(dx*w/shown_w), int(dy*h/shown_h)
        return None

    def press(self, event):
        if self.mode == "object": return self.removal.press(event)
        if event.widget is not self.left: return
        point = self.point(event)
        if point is None: return
        mode = self.tool.get()
        if mode == "Khoanh chữ nhật":
            self.rectangle_start = point
            self.rectangle = (*point, *point)
            self.show_masks.set(True)
            self.schedule_render()
            return
        if mode == "Chọn theo điểm":
            self.manual |= grow_region(self.base, point, self.brush.get(), self.tolerance.get())
            self.donor = None
            self.scan_area = None
            self.invalidate("Đã chọn vùng liên thông trong phạm vi cọ.")
        elif mode == "Lấy mẫu màu bong":
            self.wear_sample = point
            self.show_masks.set(True)
            self.status.set("Đã lấy màu tại dấu lam. Bấm Quét vùng hư nặng để dùng mẫu này.")
            self.schedule_render()
        elif mode == "Chọn nguồn ghép":
            try:
                donor_bounds(self.manual & ~self.protected, point)
                self.donor = point
                self.invalidate("Đã đặt mảng nguồn tại khung vàng.")
            except ValueError as exc:
                self.status.set(str(exc))
        else:
            self.last_point = point
            self.stroke(point, point)

    def drag(self, event):
        if self.mode == "object": return self.removal.drag(event)
        if event.widget is not self.left: return
        point = self.point(event)
        if point is None: return
        if self.rectangle_start is not None:
            x, y = self.rectangle_start
            self.rectangle = (min(x, point[0]), min(y, point[1]), max(x, point[0])+1, max(y, point[1])+1)
            self.schedule_render()
        elif self.last_point is not None:
            self.stroke(self.last_point, point)
            self.last_point = point

    def release(self, event):
        if self.mode == "object":
            self.removal.release()
            return
        if event.widget is not self.left: return
        self.last_point = None
        if self.rectangle is not None:
            x0, y0, x1, y1 = self.rectangle
            self.rectangle = self.rectangle_start = None
            if min(x1-x0, y1-y0) >= 3:
                self.manual[y0:y1, x0:x1] = True
                self.donor = self.scan_area = None
                self.invalidate("Đã khoanh vùng. Có thể tìm nguồn LBPH hoặc quét vùng hư nặng.")
            else:
                self.schedule_render()

    def stroke(self, start, end):
        radius = self.brush.get()
        h, w = self.manual.shape
        x0, x1 = max(0, min(start[0], end[0]) - radius), min(w, max(start[0], end[0]) + radius + 1)
        y0, y1 = max(0, min(start[1], end[1]) - radius), min(h, max(start[1], end[1]) + radius + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dx, dy = end[0] - start[0], end[1] - start[1]
        t = np.clip(((xx - start[0]) * dx + (yy - start[1]) * dy) / max(1, dx * dx + dy * dy), 0, 1)
        painted = (xx - start[0] - t * dx) ** 2 + (yy - start[1] - t * dy) ** 2 <= radius ** 2
        mode = self.tool.get()
        if mode == "Cọ vùng hỏng":
            self.manual[y0:y1, x0:x1] |= painted
        elif mode == "Bảo vệ chi tiết":
            self.protected[y0:y1, x0:x1] |= painted
        else:
            self.manual[y0:y1, x0:x1] &= ~painted
            self.protected[y0:y1, x0:x1] &= ~painted
            self.auto_flakes[y0:y1, x0:x1] &= ~painted
            self.auto_cracks[y0:y1, x0:x1] &= ~painted
            if self.directions is not None:
                self.directions[:, y0:y1, x0:x1] &= ~painted
        self.donor = None
        self.scan_area = None
        self.show_masks.set(True)
        self.invalidate("Đã cập nhật mặt nạ. Bấm Áp dụng phục chế để xem kết quả.")

    def schedule_render(self):
        if self.redraw_id is None:
            self.redraw_id = self.after(35, self.render)

    def draw(self, canvas, image):
        canvas.delete("all")
        h, w = image.shape[:2]
        cw, ch = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
        scale = min(cw / w, ch / h)
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        x, y = (cw - sw) // 2, (ch - sh) // 2
        canvas.photo = ImageTk.PhotoImage(Image.fromarray(image).resize((sw, sh), Image.Resampling.LANCZOS))
        canvas.create_image(x, y, anchor="nw", image=canvas.photo)
        canvas.placement = x, y, sw, sh, w, h

    def render(self):
        self.redraw_id = None
        if self.base is None:
            self.empty_view(self.left, "Mở ảnh để bắt đầu")
            self.empty_view(self.right, "Kết quả sẽ xuất hiện ở đây")
            return
        if self.mode == "object":
            return self.removal.render()
        marked = self.show_masks.get()
        preview = self.base.copy() if marked else self.base
        source_box = None
        layers = [(self.auto_flakes & ~self.protected, (236, 60, 255)),
                  (self.manual & ~self.protected, (255, 32, 30)), (self.protected, (28, 225, 100))]
        scratches = self.auto_cracks if self.directions is None else self.auto_cracks | self.directions.any(axis=0)
        layers.insert(0, (scratches & ~self.protected, (255, 153, 36)))
        if marked and self.donor is not None:
            source_box = donor_bounds(self.manual & ~self.protected, self.donor)
        if marked:
            for mask, color in layers:
                preview[mask] = (0.45 * preview[mask] + 0.55 * np.array(color)).astype(np.uint8)
        self.draw(self.left, preview)
        if self.result is None:
            self.empty_view(self.right, "Bấm Áp dụng hoặc Tự động phục chế")
        else:
            self.draw(self.right, self.result)
        if marked:
            x, y, sw, sh, w, h = self.left.placement
            for box, color in ((source_box, "#ffe35d"), (self.rectangle, "#ff8c96")):
                if box is not None:
                    sx, sy, ex, ey = box
                    self.left.create_rectangle(x + sx*sw/w, y + sy*sh/h, x + ex*sw/w, y + ey*sh/h,
                                               outline=color, width=2)
            if self.mode == "restore" and self.wear_sample is not None:
                sx, sy = self.wear_sample
                px, py = x + sx*sw/w, y + sy*sh/h
                self.left.create_oval(px-5, py-5, px+5, py+5, outline="#65dbff", width=2)

    @staticmethod
    def empty_view(canvas, text):
        canvas.placement = None
        canvas.delete("all")
        canvas.create_text(canvas.winfo_width()//2, canvas.winfo_height()//2,
                           text=text, fill=MUTED, font=("Segoe UI", 11))

    def show_fourier(self):
        if not self.need_image():
            return
        window = tk.Toplevel(self)
        window.configure(bg=BG)
        window.title("Chương 3 · Phân tích tần số")
        window.photos = []
        for column, (title, array) in enumerate(zip(("Phổ Fourier", "Gaussian thông thấp", "Thông cao"), frequency_views(self.base))):
            image = Image.fromarray(array)
            image = image.resize((max(1, image.width * 2), max(1, image.height * 2)))
            photo = ImageTk.PhotoImage(image)
            window.photos.append(photo)
            ttk.Label(window, text=title).grid(row=0, column=column, padx=7, pady=5)
            ttk.Label(window, image=photo).grid(row=1, column=column, padx=7, pady=(0, 9))

    def show_svm(self):
        ClassifierWindow(self)


class ClassifierWindow(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.configure(bg=BG)
        self.title("Chương 6–7 · Phân loại vùng đã cắt")
        self.paths = {1: (), -1: ()}
        self.model = None
        self.note = tk.StringVar(value="Chọn ít nhất 2 vùng ảnh cho mỗi nhãn để huấn luyện.")
        body = ttk.Frame(self, padding=14)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="SVM dùng LBPH của các vùng ảnh đã cắt, có kích thước và tỉ lệ tương tự.").pack(anchor="w", pady=(0, 8))
        for text, action in (
            ("Chọn ảnh mẫu bình thường", lambda: self.select_examples(-1)),
            ("Chọn ảnh mẫu có vết xước", lambda: self.select_examples(1)),
            ("Huấn luyện SVM", self.train), ("Phân loại một vùng ảnh", self.classify),
        ):
            ttk.Button(body, text=text, command=action).pack(fill="x", pady=3)
        ttk.Label(body, textvariable=self.note, wraplength=480).pack(anchor="w", pady=(8, 0))

    @staticmethod
    def get_features(path):
        with Image.open(path) as image:
            gray = image.convert("L")
            gray.thumbnail((96, 96))
            if min(gray.size) < 3:
                raise ValueError(f"Vùng {Path(path).name} quá nhỏ để tính LBPH.")
            return lbph(np.asarray(gray))

    def select_examples(self, label):
        paths = filedialog.askopenfilenames(parent=self, filetypes=IMAGE_TYPES)
        if paths:
            self.paths[label] = paths
            self.model = None
            self.note.set(f"Mẫu bình thường: {len(self.paths[-1])} · mẫu vết xước: {len(self.paths[1])}.")

    def train(self):
        if min(map(len, self.paths.values())) < 2:
            self.note.set("Cần ít nhất 2 vùng cho mỗi lớp.")
            return
        if set(self.paths[1]).intersection(self.paths[-1]):
            self.note.set("Có file được gán cả hai nhãn. Hãy chọn lại các bộ mẫu.")
            return
        try:
            vectors, labels = [], []
            self.note.set("Đang huấn luyện SVM…")
            self.update_idletasks()
            for label, paths in self.paths.items():
                for path in paths:
                    vectors.append(self.get_features(path))
                    labels.append(label)
            self.model = train_linear_svm(vectors, labels)
            self.note.set(f"Đã huấn luyện trên {len(labels)} vùng. Chọn một vùng ảnh khác để thử.")
        except (OSError, ValueError) as exc:
            self.note.set(str(exc))

    def classify(self):
        if self.model is None:
            self.note.set("Hãy huấn luyện SVM trước khi phân loại.")
            return
        path = filedialog.askopenfilename(parent=self, filetypes=IMAGE_TYPES)
        if not path:
            return
        try:
            label, score = predict(self.get_features(path), *self.model)
            self.note.set(f"{Path(path).name} · {LABEL_NAMES[label]} · f(x) = {score:+.3f}")
        except (OSError, ValueError) as exc:
            self.note.set(str(exc))


if __name__ == "__main__":
    App().mainloop()
