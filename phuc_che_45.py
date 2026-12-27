"""Phục chế vết xước và đốm sáng, tối theo chương 4 và 5."""
from itertools import count
from heapq import heappop, heappush
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import xoa_vat_the
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, Slider


# Chương 4. Phần tử cấu trúc vuông cạnh 2r + 1, quét theo hàng rồi cột.
def morphology(image, r, compare):
    result = image.copy()
    for _ in range(2):
        padded = np.pad(result, ((r, r), (0, 0)), mode="edge")
        for k in range(2*r + 1):
            compare(result, padded[k:k+len(result)], out=result)
        result = result.T
    return result

def erosion(image, r=1):
    return morphology(image, r, np.minimum)

def dilation(image, r=1):
    return morphology(image, r, np.maximum)

def opening(image, r=1):
    return dilation(erosion(image, r), r)

def closing(image, r=1):
    if image.dtype == bool: return xoa_vat_the.closing(image, r)
    return erosion(dilation(image, r), r)

def top_hat(gray, r=1):
    return gray - opening(gray, r)

def black_hat(gray, r=1):
    return closing(gray, r) - gray


# Chương 5. Phân ngưỡng trên ảnh đáp ứng, mức 0 là nền.
def threshold(response, t=None):
    if t is None: t = xoa_vat_the.otsu(response)
    return response >= max(1, t)

def estimate_parameters(gray):
    # Sai lệch điển hình so với trung bình 3×3 dùng để ước lượng nhiễu.
    noise = np.median(np.abs(gray - xoa_vat_the.local_mean(gray, 1)))
    delta = min(40, max(4, round(3 * noise)))
    limit = min(18, max(10, round(min(gray.shape)/36)))
    diff = gray - xoa_vat_the.local_mean(gray, limit)
    marks = ((diff > 2*delta) & (gray >= int(gray.max()) - 2*delta)) | (
             (diff < -2*delta) & (gray <= int(gray.min()) + 2*delta))
    # Đo độ dày vết bằng số lần co cho đến khi mất phần lõi.
    marks, r = closing(marks), 1
    while r < limit:
        marks = erosion(marks)
        if not marks.any(): break
        r += 1
    r = min(limit, 2*r - 1)
    # Chặn ngưỡng Otsu quá thấp trên ảnh có nhiều hạt nhiễu.
    bright = max(3*delta, xoa_vat_the.otsu(top_hat(gray, r)))
    dark = max(3*delta, xoa_vat_the.otsu(black_hat(gray, r)))
    margin = min(2, r//4) if noise >= 1 else 0
    return r, bright, dark, delta, margin

def watershed(gray, seeds, region):
    """Ngập dần theo gradient. Mỗi cụm seed có một nhãn, chỗ gặp nhau tạo đập."""
    height = np.pad(dilation(gray) - erosion(gray), 1)
    labels = np.pad(np.where(region, 0, -1), 1, constant_values=-1)
    core = np.pad(seeds, 1)
    queue, order, label = [], count(), 0

    def neighbors(y, x):
        return ((y-1, x), (y+1, x), (y, x-1), (y, x+1))

    def push(p, level):
        if labels[p] == 0:
            labels[p] = -2  # Đã ở trong hàng đợi. Cùng độ cao thì xét theo thứ tự vào.
            heappush(queue, (max(level, height[p]), next(order), p))

    for point in zip(*core.nonzero()):
        if labels[point]: continue
        label += 1
        labels[point] = label
        stack = [point]
        while stack:
            for p in neighbors(*stack.pop()):
                if core[p] and not labels[p]:
                    labels[p] = label
                    stack.append(p)
                elif not core[p]:
                    push(p, 0)
    if label < 2: return region.copy()

    while queue:
        level, _, p = heappop(queue)
        around = neighbors(*p)
        basins = {labels[q] for q in around if labels[q] > 0}
        if len(basins) > 1:
            labels[p] = -1
            continue
        labels[p] = basins.pop()
        for q in around: push(q, level)
    return labels[1:-1, 1:-1] > 0

def damage_mask(gray, r, bright, dark, delta, margin=0):
    seeds = np.zeros_like(gray, dtype=bool)
    grown = seeds.copy()
    # Region Growing nhiều seed. Ưu tiên điểm rất sáng hoặc tối, nới ngưỡng ở mép.
    for response, t, distance in ((top_hat(gray, r), bright, gray.max() - gray),
                                  (black_hat(gray, r), dark, gray - gray.min())):
        core = threshold(response, t) & (distance <= 2*delta)
        eligible = threshold(response, t - delta) & (distance <= 4*delta)
        seeds |= core
        if core.any(): grown |= xoa_vat_the.connected(eligible, zip(*core.nonzero()))
    if not seeds.any(): return seeds
    region = dilation(closing(grown, 2), margin)
    return watershed(gray, closing(seeds), region)

def restore(image, path):
    gray = xoa_vat_the.pixel_levels(image @ [.299, .587, .114] if image.ndim == 3 else image)
    defaults = estimate_parameters(gray)
    edits = np.zeros_like(gray, dtype=np.int8)
    seeds, last, params = [], None, None
    mask = grown = result = None
    titles = ("Ảnh gốc", "Vùng cần vá · bấm để chỉnh", "Mask nhị phân")
    fig, axes = xoa_vat_the.show_images((image, image, edits), titles, (12, 7))
    fig.subplots_adjust(bottom=.34, top=.88)
    overlay = axes[1].imshow(np.zeros((*gray.shape, 4), np.uint8), interpolation="nearest")
    axes[2].images[0].set_interpolation("nearest")
    status = fig.suptitle("", fontsize=12)
    tools = RadioButtons(fig.add_axes([.035, .075, .13, .2]), ("Seed", "Cọ tô", "Cọ tẩy"))
    settings = [("Bán kính lọc", 1, 30), ("Ngưỡng sáng", 1, 255), ("Ngưỡng tối", 1, 255),
                ("Độ chênh", 0, 60), ("Viền vá (px)", 0, 5), ("Bán kính cọ", 1, 40)]
    brush = max(2, defaults[0]//2)
    sliders = [Slider(fig.add_axes([.33, .27 - i*.045, .35, .03]), name, lo, hi, valinit=value, valstep=1)
               for i, ((name, lo, hi), value) in enumerate(zip(settings, (*defaults, brush)))]
    auto, patch, save = [Button(fig.add_axes([.765, .224 - i*.09, .2, .065]), name)
                         for i, name in enumerate(("Đặt lại tự động", "Xác nhận và vá", "Lưu ảnh PNG"))]

    def preview():
        nonlocal mask, result
        result = None
        mask = np.where(edits != 0, edits > 0, grown)
        overlay.set_data(mask[..., None] * np.array([255, 30, 10, 135], np.uint8))
        axes[2].set_title(titles[2])
        axes[2].images[0].set_data(mask)
        status.set_text(f"Mask phủ {mask.mean():.2%} ảnh · Chỉnh trên ảnh giữa rồi bấm Xác nhận và vá")
        fig.canvas.draw_idle()

    def update(event=None):
        nonlocal grown, params, last
        last = None
        values = tuple(int(s.val) for s in sliders[:-1])
        if values == params: return
        params = values
        grown = damage_mask(gray, *params)
        for point in seeds:
            grown |= xoa_vat_the.region_growing(gray, point, params[3])
        preview()

    def edit(event):
        nonlocal last, grown
        if event.inaxes is not axes[1] or fig.canvas.toolbar.mode: return
        if event.name == "motion_notify_event":
            if last is None: return
        elif event.button != 1: return
        point = (round(event.ydata), round(event.xdata))
        if not (0 <= point[0] < len(gray) and 0 <= point[1] < gray.shape[1]): return
        if tools.value_selected == "Seed":
            seeds.append(point)
            grown |= xoa_vat_the.region_growing(gray, point, params[3])
        else:
            value = 1 if tools.value_selected == "Cọ tô" else -1
            xoa_vat_the.brush_stroke(edits, last or point, point, int(sliders[-1].val), value)
            last = point
        preview()

    def action(event):
        nonlocal params, result
        if event.inaxes is auto.ax:
            edits.fill(0)
            seeds.clear()
            for slider in sliders: slider.reset()
            params = None
            return update()
        if event.inaxes is patch.ax:
            if not mask.any() or mask.all():
                status.set_text("Cần có cả vùng hỏng và vùng nền. Hãy tô hoặc tẩy trên ảnh giữa.")
            else:
                status.set_text("Đang vá các vùng đã chọn…")
                fig.canvas.draw()
                result, _ = xoa_vat_the.fill_part(image, mask)
                axes[2].images[0].set_data(result)
                axes[2].set_title("Ảnh sau khi vá")
                status.set_text("Có thể lưu PNG hoặc chỉnh lại mask trên ảnh giữa.")
        elif result is None:
            status.set_text("Hãy xác nhận mask và vá trước khi lưu.")
        else:
            dest = filedialog.asksaveasfilename(parent=fig.canvas.manager.window, defaultextension=".png",
                    filetypes=[("PNG", "*.png")], initialdir=path.parent, initialfile=path.stem + "_phuc_che.png")
            if not dest: return
            if Path(dest).resolve() == path.resolve() or Path(dest).suffix.lower() != ".png":
                status.set_text("Hãy chọn tên PNG khác ảnh gốc.")
            else:
                try:
                    plt.imsave(dest, xoa_vat_the.pixel_levels(result), cmap="gray", vmin=0, vmax=255)
                    status.set_text(f"Đã lưu {Path(dest).name}")
                except OSError as error:
                    status.set_text(str(error))
        fig.canvas.draw_idle()

    for button in (auto, patch, save): button.on_clicked(action)
    fig.canvas.mpl_connect("button_press_event", edit)
    fig.canvas.mpl_connect("motion_notify_event", edit)
    fig.canvas.mpl_connect("button_release_event", update)  # Tính lại khi thả thanh trượt.
    update()
    xoa_vat_the.interact(fig)

def main():
    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(parent=root, title="Chọn ảnh cần phục chế",
            filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("Tất cả", "*.*")])
    root.destroy()
    if not path: return
    try:
        image = xoa_vat_the.read_image(path)
    except (OSError, ValueError) as error:
        return messagebox.showerror("Không đọc được ảnh", str(error))
    restore(image, Path(path))

if __name__ == "__main__":
    main()
