# region 1. Xóa vật thể
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, RectangleSelector, Slider
import ctypes
import tkinter as tk
from tkinter import filedialog

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

USE_MEDIAN, SHOW_THRESHOLDS = False, False

def read_image(path):  # Đọc ảnh và chuẩn hóa về [0, 1].
    image = plt.imread(path)
    scale = np.iinfo(image.dtype).max if image.dtype.kind in "ui" else 1
    image = np.clip(image.astype(np.float32) / scale, 0, 1)
    if image.ndim == 3 and image.shape[2] == 4:  # Ghép PNG lên nền trắng.
        return image[..., :3] * image[..., 3:] + (1 - image[..., 3:])
    return image

def pixel_levels(image, use_median=False):
    values = np.rint(255 * image).astype(np.uint8)
    if not use_median: return values
    padded = np.pad(values, [(1, 1)]*2 + [(0, 0)]*(image.ndim-2), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))  # Từng kênh riêng.
    return np.stack([np.median(row, axis=(-2, -1)) for row in windows]).astype(np.uint8)

def box_sum(values, side):  # Tổng cửa sổ vuông bằng ảnh tích phân.
    if side == 3 and values.dtype == bool:  # Cửa sổ nhỏ chỉ cần hai lượt cộng.
        s = np.add(values[:-2], values[1:-1], dtype=np.uint8) + values[2:]
        return (s[:, :-2] + s[:, 1:-1] + s[:, 2:]).astype(float)
    s = np.pad(values, (1, 0)).cumsum(0, dtype=float)
    s.cumsum(1, out=s)
    return s[side:, side:] - s[:-side, side:] - s[side:, :-side] + s[:-side, :-side]

def local_mean(values, r):
    return box_sum(np.pad(values, r, mode="edge"), 2*r+1) / (2*r+1)**2

def closing(mask, r):
    """Đóng bằng giãn rồi co. Mỗi lượt OR gộp hai cửa sổ chồng nhau."""
    for _ in range(2):
        a, n = np.pad(mask, r), 2*r
        while n:
            d = (n+1)//2
            a = a[:-d] | a[d:]
            a, n = a[:, :-d] | a[:, d:], n-d
        mask = ~a
    return mask

def otsu(gray):
    hist = np.bincount(gray.ravel(), minlength=256)
    n0, sums = hist.cumsum()[:-1], (hist * np.arange(256)).cumsum()
    valid = np.flatnonzero((n0 > 0) & (n0 < gray.size))
    if not valid.size: return int(gray.flat[0])
    a, b = n0[valid], gray.size - n0[valid]
    diff = sums[valid] / a - (sums[-1] - sums[valid]) / b
    score = (a / gray.size) * (b / gray.size) * diff**2
    return int(valid[score.argmax()] + 1)

def adaptive_threshold(gray, size=11, c=2):
    if size < 3 or size % 2 == 0:
        raise ValueError("Kích thước cửa sổ phải lẻ và từ 3 trở lên.")
    return gray > local_mean(gray, size // 2) - c

def region_growing(levels, seed, delta):  # Phân vùng từ điểm chọn.
    y, x = seed
    if not (0 <= y < levels.shape[0] and 0 <= x < levels.shape[1] and 0 <= delta <= 255):
        raise ValueError("Seed phải nằm trong ảnh và delta phải thuộc [0, 255].")
    channels = np.atleast_3d(levels).transpose(2, 0, 1)  # Một hoặc ba kênh.
    distance = sum((c.astype(np.int32) - int(c[seed]))**2 for c in channels)
    return connected(distance <= len(channels) * delta**2, [seed])

def connected(eligible, seeds):
    """Region Growing bốn hướng (C5, tr. 56–59), xét cả đoạn ngang mỗi lượt."""
    mask, pending = np.zeros_like(eligible), list(seeds)
    stops = np.logical_not(np.pad(eligible, ((0, 0), (1, 1))))  # Hai cột chặn cho argmax.
    while pending:
        y, x = pending.pop()
        if mask[y, x]: continue
        left, right = x - int(stops[y, x::-1].argmax()), x + 1 + int(stops[y, x+2:].argmax())
        mask[y, left:right] = True
        for row in (y-1, y+1):
            if 0 <= row < len(mask):
                run = eligible[row, left:right] & ~mask[row, left:right]
                run[1:] &= ~run[:-1]  # Chỉ đưa đầu mỗi đoạn mới vào ngăn xếp.
                pending.extend((row, left + int(i)) for i in run.nonzero()[0])
    return mask

def path_cost(steps, points=()):  # Chi phí lan từ biên hoặc seed qua các bước đổi màu.
    cost = np.full((steps[1].shape[0], steps[0].shape[1]), np.inf, dtype=np.float32)
    if len(points):
        cost[points if isinstance(points, np.ndarray) else tuple(zip(*points))] = 0
    else:
        cost[[0, -1], :] = cost[:, [0, -1]] = 0
    for step in (steps[0], steps[1].T.copy()) * 2:
        for rows, costs in ((cost, step), (cost[::-1], step[::-1])):
            for prev, row, delta in zip(rows, rows[1:], costs):
                np.minimum(row, prev + delta, out=row)
        cost = cost.T.copy()  # Quét trục kế tiếp trên từng hàng liên tục.
    return cost

def color_weight(levels, weights):  # Chiếu ngược histogram để gán trọng số cho các màu gần nhau.
    channels = np.atleast_3d(levels).transpose(2, 0, 1)
    bins = (32,) * len(channels)
    index = np.ravel_multi_index(channels // 8, bins)
    def histogram(w):
        hist = np.bincount(index.ravel(), weights=w, minlength=np.prod(bins)).reshape(bins)
        for axis in range(len(bins)):
            rows = hist.swapaxes(0, axis)
            padded = np.pad(rows, [(1, 1)] + [(0, 0)] * (len(bins)-1))
            rows[:] = padded[:-2] + 2 * rows + padded[2:]
        return hist.ravel()
    return (histogram(weights.ravel()) / np.maximum(histogram(None), 1))[index]

def subject_map(levels):  # Kết hợp khác biệt màu nền và chi phí lan từ khung ảnh.
    frame = np.ones(levels.shape[:2], dtype=bool)
    radius, band = max(1, round(min(frame.shape)/130)), max(1, round(min(frame.shape)*0.018))
    frame[band:-band, band:-band] = False
    contrast = np.clip(1 - color_weight(levels, frame) / frame.mean(), 0, 1)
    contrast = 0.85 * local_mean(contrast, radius) + 0.15 * contrast
    channels = np.atleast_3d(levels).transpose(2, 0, 1)
    colors = np.stack([local_mean(c, radius) for c in channels], axis=2).astype(np.float32)
    steps = [np.sqrt(np.mean(np.diff(colors, axis=i)**2, axis=2))**1.15 for i in (0, 1)]
    cost = path_cost(steps)
    barrier = np.minimum(1, cost / max(1, np.percentile(cost, 97)))
    score = np.rint(255 * (0.55 * contrast + 0.45 * barrier)).astype(np.uint8)
    for step in steps: step += 0.01  # Phân biệt khoảng cách đến các seed trên vùng phẳng.
    return steps, score, otsu(score)

def refine_mask(levels, model, seeds, mask, expansion):
    """Khi vùng lan quá rộng, học màu gần seed rồi cho vật và nền lan cạnh tranh."""
    steps, score, _ = model
    (h, w), r = mask.shape, max(1, round(min(mask.shape)/100))
    broad = mask.mean() > 1/3 and mask[h//2, w//2]
    dy, dx = np.std(np.where(region_growing(levels, seeds[0], 25)), axis=1)
    if max(dy, dx) < min(h, w)/50:
        if not broad: return mask
        dy, dx = np.std(np.where(mask), axis=1)
    sy, sx = (0.36, 0.15) if dy > dx else (0.15, 0.36)
    center = np.array(mask.shape) / 2  # Khi mask tràn, ưu tiên vật ở giữa ảnh.
    offset = seeds[0] - center
    cy, cx = center + offset / 8 if broad and np.all(abs(offset) < 0.65*center) else seeds[0]
    y, x = np.ogrid[:h, :w]
    near = np.exp(-0.5 * (((y-cy)/(h*sy))**2 + ((x-cx)/(w*sx))**2))
    prob = (2*color_weight(levels, near) + near + score/255) / 4
    rough = local_mean(prob, r//2) > (0.46 + (128-expansion)/255)
    rough = connected(closing(~closing(~rough, r), 2*r), seeds)
    core, outside = local_mean(rough, 3*r) > 0.95, local_mean(rough, 6*r) < 0.02
    if not core.any() or not outside.any(): return mask
    core[tuple(zip(*seeds))] = True
    region = closing(path_cost(steps, core) < 0.85 * path_cost(steps, outside), r)
    prob, nearby = color_weight(levels, region), local_mean(region, 10*r) > 0.01
    refined = (region & (prob > 0.16)) | (nearby & (prob > max(0.45, region.mean())))
    if broad:  # Thu lại vùng tối sát vật và bỏ các màu ít xuất hiện trong lõi.
        refined |= (local_mean(region, 4*r) > 0.04) & (score < 75) & (prob > 0.14)
        refined &= local_mean(color_weight(levels, core), r) > 0.09
    refined = local_mean(refined, r//2) > 0.5
    return closing(~closing(~refined, r//2) if broad else refined, r)

def subject_mask(levels, model, seeds, expansion):
    _, score, threshold = model
    eligible = closing(score >= np.clip(threshold + 8 + (128 - expansion), 1, 255), 1)
    for seed in seeds:
        if not eligible[seed]: eligible |= region_growing(levels, seed, 15)
    border = np.concatenate((levels[0], levels[-1], levels[:, 0], levels[:, -1]))
    if np.all(border == border[0]) and all(np.any(levels[p] != border[0]) for p in seeds):
        return connected(eligible & np.atleast_3d(levels != border[0]).any(axis=2), seeds)  # Giữ khe nền.
    mask = connected(eligible, seeds)
    if threshold and mask.mean() > 0.25 and score[mask].mean() < 190:
        mask = connected(refine_mask(levels, model, seeds, mask, expansion), seeds)
    return ~connected(~np.pad(mask, 1), [(0, 0)])[1:-1, 1:-1]

def seam(error):  # Tìm đường ghép từ trên xuống có tổng sai khác màu nhỏ nhất.
    cost = np.pad(error, ((0, 0), (1, 1)), constant_values=np.inf)
    for prev, row in zip(cost, cost[1:]):
        row[1:-1] += np.minimum(np.minimum(prev[:-2], prev[2:]), prev[1:-1])
    path = np.empty(len(cost), dtype=int)
    x = path[-1] = cost[-1].argmin() - 1
    for y in range(len(path) - 2, -1, -1):
        x = path[y] = x + cost[y, x:x+3].argmin() - 1
    return np.arange(error.shape[1]) >= path[:, None]

def cut_gap(group, points):  # Ưu tiên chỗ thắt của mask giữa hai điểm cách xa nhau.
    best = (0,)
    for axis in (0, 1):
        width = group.sum(axis=1-axis)
        peak = np.minimum(np.maximum.accumulate(width), np.maximum.accumulate(width[::-1])[::-1])
        neck = (peak - width) / np.maximum(peak, 1)
        order = sorted(points, key=lambda p: p[axis])
        for p, q in zip(order, order[1:]):
            a, b = p[axis], q[axis]
            gap = (b-a) * (1 + 4*neck[a:b+1].max())
            if gap > best[0]:
                best = gap, axis, a, b, p[1-axis]+q[1-axis], neck[a:b+1]
    return best[1:]

def split_labels(mask, steps, seeds, markers, background=()):
    """Dùng chung đường cắt. Shift gán nhãn 0 (nền), Ctrl tạo nhãn mới."""
    if outside := [p for p in background if not mask[p]]:
        points = seeds + markers
        mask = connected(mask & (path_cost(steps, points) < 1.5 * path_cost(steps, outside)), points)
    labels = mask.astype(np.int32)
    ids = dict.fromkeys(seeds, 1) | {p: i for i, p in enumerate(markers, 2)}
    ids.update((p, 0) for p in background if mask[p])
    pending = [(mask, ids)] if len(ids) > len(seeds) else []
    while pending:
        group, ids = pending.pop()
        first = next(iter(ids))
        if len(set(ids.values())) == 1:
            labels[group] = ids[first]
            continue
        part = connected(group, [first])
        if all(part[p] for p in ids):
            axis, a, b, mid, neck = cut_gap(group, ids)
            area = group.swapaxes(1, axis)
            edge = np.pad(steps[axis].swapaxes(1, axis), ((0, 0), (1, 0)))
            y, x = np.indices(area.shape, sparse=True)
            cost = area * (4/(4+edge) - 0.4) + 0.5*(x-(a+b)/2)**2/((b-a)**2+(2*y-mid)**2)
            if neck.max() > 0.22:  # Chỗ thắt rõ được ưu tiên hơn biên màu bên trong vật.
                offset = (x - a - neck.argmax()) / max(3, 0.16*(b-a))
                cost = 0.1*cost + 0.5*area + offset**2
            low, high = [p for p in ids if p[axis] <= a], [p for p in ids if p[axis] >= b]
            cost[[p[1-axis] for p in low], :a+1] = np.inf
            cost[[p[1-axis] for p in high], b+1:] = np.inf
            other = connected(group & seam(cost).swapaxes(1, axis), high)
            part = connected(group & ~other, low)  # Lan lại sau khi cắt để loại mảnh rời.
        for region in (part, group & ~part):
            pending.append((region, {p: n for p, n in ids.items() if region[p]}))
    return labels

def sticker(image, mask, counts=None):  # Cắt sát vùng chọn và làm mềm mép nhãn.
    y, x = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    crop = np.s_[y[0]:y[-1]+1, x[0]:x[-1]+1]
    selected = mask[crop]
    rgb = image[crop] if image.ndim == 3 else np.broadcast_to(image[crop][..., None], (*selected.shape, 3))
    neighbors = counts[crop] if counts is not None else box_sum(np.pad(selected, 1), 3)
    alpha = (selected * (0.5 + neighbors / 18)).astype(np.float32)
    return np.dstack((rgb * selected[..., None], alpha)).astype(np.float32, copy=False)

def repeat_period(gray, known):  # Tìm độ dịch khớp nền tốt hơn rõ rệt so với nửa chu kỳ.
    y, x = np.random.default_rng(0).integers(gray.shape, size=(min(gray.size, 16384), 2)).T
    reference, valid, errors = gray[y, x], known[y, x], [0.0]
    for gap in range(1, min(128, len(gray) // 3) + 2):
        rows = (y + gap) % len(gray)
        both = (rows > y) & valid & known[rows, x]
        diff = np.abs(gray[rows, x] - reference)[both]
        errors.append(np.minimum(diff, 0.05).mean() if diff.size else 1)
        if gap >= 3 and errors[-3] > errors[-2] <= errors[-1] and errors[-2] < 0.72 * errors[(gap-1)//2]:
            return gap - 1

def repeating_background(image, known):  # Lấy trung vị các điểm cùng vị trí trong mỗi ô.
    gray = image.mean(axis=2)
    dy = repeat_period(gray, known)
    if not dy or not (dx := repeat_period(gray.T, known.T)): return None
    h, w = known.shape
    rows, cols = h // dy, w // dx
    crop = np.s_[:rows*dy, :cols*dx]
    blocks = np.where(known[crop][..., None], image[crop], np.nan).reshape(rows, dy, cols, dx, -1)
    if np.isnan(blocks[..., 0]).all(axis=(0, 2)).any(): return None
    pattern = np.nanmedian(blocks, axis=(0, 2))
    predicted = pattern[np.arange(h)[:, None] % dy, np.arange(w) % dx]
    error = np.abs(predicted[known] - image[known]).mean(axis=1)  # Loại chu kỳ giả.
    return predicted if np.median(error) < 0.02 and pattern.std(axis=(0, 1)).max() > 0.01 else None

def match_border(result, labels):  # Lan độ lệch màu ở mép vào trong, giữ chi tiết từng mảnh.
    around = (np.s_[:-2, 1:-1], np.s_[2:, 1:-1], np.s_[1:-1, :-2], np.s_[1:-1, 2:])
    pixels = np.pad(result, ((1, 1), (1, 1), (0, 0)), mode="edge")
    neighbors = np.pad(labels, 1, mode="edge")
    bias = sum((pixels[k] - result) * ((neighbors[k] >= 0) & (neighbors[k] != labels))[..., None]
               for k in around)
    hole, shift = labels[..., None] > 0, np.zeros_like(pixels)
    for _ in range(24):
        shift[1:-1, 1:-1] = (sum(shift[k] for k in around) + bias) * hole / 4
    return np.clip(result + np.clip(shift[1:-1, 1:-1], -0.12, 0.12), 0, 1)

def fill_part(image, original_mask, target=np.s_[:, :], source=None, keep=False):
    """Ghép từng mảnh nền thật. Mỗi pixel trên vùng giao chỉ thuộc một mảnh."""
    hole, clean = np.zeros_like(original_mask), np.zeros_like(original_mask)
    hole[target] = original_mask[target]
    hole[keep] = False
    ys, xs = np.where(hole)
    if not ys.size: raise ValueError("Hãy khoanh một phần của mask.")
    original_mask = original_mask | keep
    clean[source] = ~original_mask[source]  # Với source=None, cả hai vế lấy toàn ảnh.
    if not clean.any(): raise ValueError("Vùng mẫu cần có nền nằm ngoài vật thể.")
    rgb = np.atleast_3d(image)
    varied = rgb[clean].std(axis=0).mean() > 0.15  # Nền ít màu ưu tiên kết cấu cùng hàng.
    side = min(int(np.clip(np.sqrt(ys.size) / (8.5 if varied else 6), 10, 49)), *hole.shape)
    while not (valid := box_sum(clean, side) == side**2).any(): side = max(1, side * 3 // 4)
    rows, cols = np.where(valid)
    if source is not None and side < 3:
        raise ValueError("Hãy khoanh vùng có ít nhất một mảnh nền sạch 3×3 pixel.")

    result, labels = rgb.copy(), np.zeros_like(hole, dtype=int)
    labels[keep], labels[hole] = -1, -2  # Điểm được bảo vệ và điểm còn thiếu.
    gray = rgb.mean(axis=2)
    detail = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    detail[:, 1:][original_mask[:, 1:] | original_mask[:, :-1]] = 0
    sharpness = box_sum(detail, side) / side**2
    brightness = None if varied else box_sum(gray, side) / side**2
    used, rng = np.zeros(valid.shape, dtype=np.float32), np.random.default_rng(0)
    overlap = round(0.42*side) if varied else side // 3
    step, w = side - overlap, hole.shape[1]
    pixels = rgb.reshape(-1, rgb.shape[2]).T.copy()  # Mỗi kênh liên tục trong bộ nhớ.
    top, bottom, left, right = ys[0], ys[-1], xs.min(), xs.max()
    starts = range(max(0, left-overlap), right+1, step)
    available = np.flatnonzero(valid.any(axis=1))
    for y in range(max(0, top-overlap), bottom+1, step):
        strip = np.flatnonzero(hole[y:y+side].any(axis=0))
        if not strip.size: continue
        center = np.clip(y, rows[0], rows[-1])  # np.where đã sắp mẫu theo hàng.
        reach = np.abs(available-center).min() + (2*side if varied else side//2)
        lo, hi = rows.searchsorted([center-reach, center+reach+1])
        visible = ~original_mask[y:y+side]
        sharp = detail[y:y+side].sum() / max(1, visible.sum())
        if varied:  # Tìm mẫu cùng hàng/cột, đi từ hai mép vào.
            start, end = rows.searchsorted([center-5*side, center+5*side+1])
            same_row, bx = np.flatnonzero(rows[start:end] == y), cols[start:end]
            mid = (strip[0] + strip[-1] - side) / 2
            order = sorted(starts, key=lambda x: -abs(x-mid))
        else:
            level = gray[y:y+side][visible].mean() if visible.any() else gray[clean].mean()
            order = starts
        for x in order:
            region = np.s_[y:y+side, x:x+side]
            tile = labels[region]
            missing = tile == -2
            if not missing.any(): continue
            sample = lo + rng.choice(hi-lo, min(240, hi-lo), replace=False)
            if varied:
                aligned = bx == x
                aligned[same_row] = abs(bx[same_row]-x) <= 5*side
                sample = np.append(sample, start + np.flatnonzero(aligned))
            sy, sx = rows[sample], cols[sample]
            texture = np.abs(np.log((sharpness[sy, sx] + 0.005)/(sharp + 0.005)))
            if varied:  # Ưu tiên giữ thẳng các đường ngang, dọc và cùng độ chi tiết.
                cost = 0.003 * ((sy-y)**2 + (sx-x)**2) / side**2 + 0.025*texture
                cost += 0.07 * np.minimum(abs(sy-y), abs(sx-x)).clip(0, side) / side
            else:
                distance = 0.04 * ((sy-center)/side)**2 + 0.025 * ((sx-x)/w)**2
                cost = 0.075 * texture + distance + 0.55 * np.abs(brightness[sy, sx] - level)
            cost += used[sy, sx]
            dy, dx = np.where(tile >= 0)
            if dy.size:
                weight = np.where(original_mask[y+dy, x+dx], 0.75, 1.0) if varied else 1.0
                rank, limit = cost.argsort(), np.inf  # Sai khác màu chỉ có thể làm tăng chi phí.
                for ids in (rank[:12], rank[12:]):
                    ids = ids[cost[ids] <= limit]
                    if not ids.size: break
                    diff = pixels.take((sy[ids]*w + sx[ids])[:, None] + (dy*w + dx), axis=1)
                    diff -= result[y+dy, x+dx].T[:, None, :]
                    cost[ids] += (np.abs(diff, out=diff).mean(axis=0) * weight).mean(axis=1)
                    limit = cost[ids].min()
            best = cost.argmin()
            a, b = sy[best], sx[best]
            used[max(0, a-overlap):a+overlap+1, max(0, b-overlap):b+overlap+1] += 0.01 if varied else 0.035
            patch = rgb[a:a+tile.shape[0], b:b+tile.shape[1]]
            if not varied and sharp > sharpness[a, b]:  # Bù chi tiết nếu mẫu mềm hơn nền.
                light = patch.mean(axis=2)
                gain = np.clip(sharp / max(0.003, sharpness[a, b]) - 1, 0, 1.5)
                patch = np.clip(patch + gain * (light - local_mean(light, 1))[..., None], 0, 1)
            take = hole[region].copy()
            if overlap:
                error = np.where(tile < 0, 0, ((result[region] - patch)**2).mean(axis=2))
                direction = -1 if varied and x > mid else 1
                take[:, ::direction][:, :overlap] &= seam(error[:, ::direction][:, :overlap])
                take[:overlap] &= seam(error[:overlap].T).T
            take |= missing
            result[region][take], tile[take] = patch[take], 1 + y*w + x
    bounds = np.s_[max(0, top-1):bottom+2, max(0, left-1):right+2]
    result[bounds] = match_border(result[bounds], labels[bounds])
    return result.reshape(image.shape), hole

def protect_neighbors(image, mask, keep):  # Tránh lấy mẫu từ vật sát mask khi chưa tách nhãn.
    if image.ndim != 3: return keep, None
    valid = ~(mask | keep)
    channel = image[valid].mean(axis=0).argmax()
    bg = image[..., channel] > np.delete(image, channel, axis=2).max(axis=2) + 0.02
    if bg[valid].mean() > 0.75 and bg[mask].mean() < 0.25:
        dense = local_mean(~bg & valid, max(2, round(min(mask.shape)/45))) > 0.46
        return keep | (dense & ~mask), bg
    return keep, None

def restore_background(image, mask, keep=False):  # Khử viền trên bản sao của mask.
    keep, background = protect_neighbors(image, mask, keep)
    area, free, limit = mask.copy(), np.logical_not(keep), 1.5 * mask.sum()

    def expand(extra):
        candidate = area | (extra & free)
        return area if (candidate | keep).all() or candidate.sum() > limit else candidate

    for _ in range(4):  # Chỉ lan dọc biên liên tục.
        area = expand(box_sum(np.pad(area, 1), 3) >= 2)
    rgb = np.atleast_3d(image)
    if (pattern := repeating_background(rgb, free & ~area)) is not None:
        area = mask | (area & (np.abs(pattern - rgb).mean(axis=2) > 0.04))  # Giữ mép đúng màu.
        result = np.where(area[..., None], pattern, rgb)
        return result.reshape(image.shape).astype(image.dtype, copy=False), area

    if background is not None:  # Loại vệt sát vật thể khi nền có một kênh màu trội.
        fringe = area.copy()
        for _ in range(5):
            fringe |= (box_sum(np.pad(fringe, 8), 17) >= 6) & ~background & free
        area = expand(box_sum(np.pad(fringe, 3), 7) > 0)
    area = expand(box_sum(np.pad(area, 9), 19) > 0.75 * 19**2)  # Bỏ lỗ nhỏ khi lấy mẫu.
    return fill_part(image, area, keep=keep)

def show_images(images, titles, size):
    fig, axes = plt.subplots(1, len(images), figsize=size)
    for ax, data, title in zip(axes, images, titles):
        ax.imshow(data, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.set_axis_off()
    fig.tight_layout()
    return fig, axes

def interact(fig):
    fig.canvas.mpl_connect("close_event", lambda _: fig.canvas.stop_event_loop())
    plt.show(block=False)
    fig.canvas.start_event_loop(0)

def restore_parts(image, mask, keep=False):
    result, area = restore_background(image, mask, keep)
    titles = ("Kết quả · khoanh phần muốn sửa", "Ảnh gốc · khoanh nền mẫu")
    fig, axes = show_images((result, image), titles, (12, 6))
    fig.subplots_adjust(bottom=0.20, top=0.88)
    accepted, history, boxes = None, [], [None, None]
    axes[1].imshow(mask[..., None] * np.array([255, 0, 0, 120], np.uint8), interpolation="nearest")
    status = fig.suptitle("Đã tự điền từ nền xung quanh. Bấm Hoàn tất hoặc khoanh hai vùng để sửa.")

    def select(index, start, end):
        points = np.array([(p.ydata, p.xdata) for p in (start, end)])
        lo, hi = np.sort(np.clip(points+0.5, 0, np.array(mask.shape)-1).astype(int), axis=0)
        boxes[index] = tuple(map(slice, lo, hi+1))
    style = dict(facecolor="none", edgecolor="lime", linewidth=2)
    selectors = [RectangleSelector(ax, lambda a, b, i=i: select(i, a, b), button=[1], props=style,
                                   interactive=True, ignore_event_outside=True) for i, ax in enumerate(axes)]

    def edit(event):
        nonlocal result, accepted
        if event.inaxes in (finish.ax, cancel.ax):
            accepted = result if event.inaxes is finish.ax else None
            return plt.close(fig)
        if event.inaxes is undo.ax:
            if not history: return
            changed, previous = history.pop()
            result[changed] = previous
        else:
            try:
                if None in boxes:
                    raise ValueError("Hãy khoanh cả vùng đích bên trái và nền mẫu bên phải.")
                protected, _ = protect_neighbors(image, mask, keep)
                updated, changed = fill_part(result, area, *boxes, keep=protected)
            except ValueError as error:
                status.set_text(str(error))
                return fig.canvas.draw_idle()
            history.append((changed, result[changed]))
            result = updated
        axes[0].images[0].set_data(result)
        status.set_text("Bấm Hoàn tất hoặc khoanh hai vùng để chỉnh tiếp.")
        for selector in selectors: selector.clear()
        boxes[:] = [None, None]
        fig.canvas.draw_idle()

    actions = ("Điền phần này", "Lùi một phần", "Hoàn tất", "Hủy")
    _, undo, finish, cancel = buttons = [
        Button(fig.add_axes([0.10 + 0.205*i, 0.055, 0.18, 0.065]), title) for i, title in enumerate(actions)]
    for button in buttons: button.on_clicked(edit)
    interact(fig)
    return accepted

def brush_stroke(edits, start, end, radius, value):  # Tô số nhãn hoặc ghi -1 để tẩy.
    steps = max(abs(a-b) for a, b in zip(start, end)) + 1
    yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
    disk = yy**2 + xx**2 <= radius**2  # Tính đầu cọ một lần cho cả nét.
    for y, x in np.rint(np.linspace(start, end, steps)).astype(int):
        patch = edits[max(0,y-radius):y+radius+1, max(0,x-radius):x+radius+1]
        dy, dx = max(0, radius-y), max(0, radius-x)
        patch[disk[dy:dy+patch.shape[0], dx:dx+patch.shape[1]]] = value

def choose_mask(image, levels, initial_delta=15):
    fig, ax = plt.subplots(figsize=(11, 7))
    fig.subplots_adjust(left=0.03, right=0.7, bottom=0.30, top=0.89)
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    overlay = np.zeros((*levels.shape[:2], 4), dtype=np.uint8)
    layer = ax.imshow(overlay, interpolation="nearest")
    marks = [ax.plot([], [], style, color=color, markersize=10)[0]
             for style, color in [("+", "yellow"), ("x", "cyan"), ("+", "lime")]]
    ax.set_axis_off()
    cutout = fig.add_axes([0.72, 0.42, 0.25, 0.4], facecolor="#263241", xticks=[], yticks=[])
    thumb = cutout.imshow(np.zeros((1, 1, 4)), extent=(0, 1, 0, 1))
    save = Button(fig.add_axes([0.765, 0.32, 0.16, 0.055]), "Lưu nhãn PNG")
    tools = RadioButtons(fig.add_axes([0.03, 0.04, 0.16, 0.21]), ("Chủ thể", "Seed", "Cọ tô", "Cọ tẩy"))
    steps, score, t = model = subject_map(levels)
    expansion = 128 + round(0.45*t) if np.median(score) < 0.2*t else 128  # Giữ viền nhạt trên nền đều.
    slider = Slider(fig.add_axes([0.36, 0.20, 0.45, 0.035]), "Độ lan", 0, 255, valinit=expansion, valstep=1)
    radius = Slider(fig.add_axes([0.36, 0.13, 0.45, 0.035]), "Bán kính cọ (px)", 1, 60, valinit=5, valstep=1)
    confirm = Button(fig.add_axes([0.32, 0.035, 0.24, 0.06]), "Xác nhận mask")
    cancel = Button(fig.add_axes([0.59, 0.035, 0.12, 0.06]), "Hủy")
    seeds, background, markers = [], [], []
    automatic, active, base_mask = True, 1, None
    grown, edits = np.zeros((2, *score.shape), dtype=np.int32)
    preview, other, last, accepted = None, None, None, (None, None)
    colors = np.array([[35,135,255,115], [42,215,136,115], [171,102,255,115], [240,181,32,115]])

    def redraw(region=None):
        nonlocal preview, other
        s = region or np.s_[:, :]
        labels = np.where(edits[s], edits[s], grown[s])
        selected, rgba = labels == active, overlay[s]
        rest = (labels > 0) & ~selected
        counts = box_sum(np.pad(selected, 1, mode="edge" if region else "constant"), 3)
        rgba[:] = (255, 40, 30, 0)
        rgba[selected, 3] = 100
        if rest.any(): rgba[rest] = colors[(labels[rest]-1) % len(colors)]
        rgba[selected & (counts < 9)] = 255  # Biên = mask trừ ảnh co (C4, tr. 31).
        if region:  # Khi kéo cọ, chỉ vẽ lại phần vừa sửa ở tọa độ ảnh gốc.
            y, x = region
            extent = (x.start-.5, x.stop-.5, y.stop-.5, y.start-.5)
            patch = matplotlib.image.AxesImage(ax, extent=extent, transform=ax.transData, interpolation="nearest")
            alpha = rgba[..., 3:].astype(np.float32) / 255
            patch.set_data(np.atleast_3d(image[s])*(1-alpha) + rgba[..., :3]*(alpha/255))
            ax.draw_artist(patch)
            return fig.canvas.blit(ax.bbox)
        preview, other = selected, rest
        layer.set_data(overlay)
        label = sticker(image, preview, counts) if preview.any() else np.zeros((1, 1, 4))
        thumb.set(data=label, extent=(0, label.shape[1], 0, label.shape[0]))
        for mark, points in zip(marks, (seeds, background, markers)):
            mark.set_data([x for y, x in points], [y for y, x in points])
        cutout.set_title(f"Nhãn {active}/{1+len(markers)}" if markers else "Nhãn tách nền")
        hint = "Bấm vùng màu để chọn" if markers else "Trái chọn · Phải thêm"
        hint += " · Shift + trái loại nền · Ctrl + trái tách nhãn" if automatic else ""
        hint = "Giữ và kéo chuột trái trên ảnh" if tools.value_selected.startswith("Cọ") else hint
        ax.set_title(f"{tools.value_selected} · Mask phủ {preview.mean():.1%} ảnh\n{hint}")
        fig.canvas.draw_idle()

    def regrow(value=None):
        nonlocal base_mask
        if automatic and seeds:
            if value is not None:  # Shift và Ctrl dùng lại mask đã có.
                base_mask = subject_mask(levels, model, seeds + markers, int(value))
            grown[:] = split_labels(base_mask, steps, seeds, markers, background)
        else:
            grown.fill(False)
            for seed in seeds: grown[:] |= region_growing(levels, seed, int(slider.val))
        redraw()

    def switch_tool(tool):
        nonlocal automatic, active
        if tool.startswith("Cọ") or automatic == (tool == "Chủ thể"): return redraw()
        automatic, active = tool == "Chủ thể", 1
        background[:] = markers[:] = []
        edits[edits > 1] = 1
        slider.label.set_text("Độ lan" if automatic else "Độ chênh")
        slider.set_val(expansion if automatic else initial_delta)

    def mouse(event):
        nonlocal last, active
        if event.name in ("button_release_event", "figure_leave_event") or event.inaxes is not ax:
            if last is not None: redraw()
            last = None
            return
        if ax.get_navigate_mode() or (event.name == "motion_notify_event" and last is None): return
        y, x = pos = (int(event.ydata + 0.5), int(event.xdata + 0.5))
        if pos == last or not (0 <= y < grown.shape[0] and 0 <= x < grown.shape[1]): return
        if (tool := tools.value_selected).startswith("Cọ"):
            if event.button == 1 or last:
                start, r = last or pos, int(radius.val)
                brush_stroke(edits, start, pos, r, active if tool == "Cọ tô" else -1)
                last = pos
                lo = np.maximum(0, np.minimum(start, pos)-r-1)
                hi = np.minimum(grown.shape, np.maximum(start, pos)+r+2)
                redraw(tuple(map(slice, lo, hi)))
            return
        keys = set(getattr(event, "modifiers", ())) | {event.key}
        if event.button not in (1, 3): return
        if event.button == 3:
            if pos in background: background.remove(pos)
            if pos not in seeds + markers: seeds.append(pos)
        elif automatic and keys & {"shift", "control", "ctrl"}:
            if "shift" not in keys and not grown[pos]:
                ax.set_title("Ctrl + trái vào vật khác trong vùng đã chọn.")
                return fig.canvas.draw_idle()
            if not seeds or pos in seeds + markers + background: return
            (background if "shift" in keys else markers).append(pos)
            return regrow()
        elif markers and (clicked := edits[pos] or grown[pos]) > 0:
            active = int(clicked)
            return redraw()
        else:
            active, seeds[:] = 1, [pos]
            background[:] = markers[:] = []
            edits.fill(0)
        regrow(slider.val)

    def finish(event):
        nonlocal accepted
        confirming = event.inaxes is confirm.ax
        if not preview.any() or preview.all() or (confirming and (preview | other).all()):
            ax.set_title("Hãy chọn vùng có cả vật thể và nền.")
        elif confirming:
            accepted = preview, other
            return plt.close(fig)
        elif path := filedialog.asksaveasfilename(title="Lưu nhãn", defaultextension=".png",
                                                 filetypes=[("PNG", "*.png")]):
            try:
                plt.imsave(path, thumb.get_array(), format="png")
                ax.set_title(f"Đã lưu {Path(path).name}")
            except OSError as error:
                ax.set_title(f"Lỗi lưu nhãn: {error}")
        fig.canvas.draw_idle()

    for event in ("button_press_event", "motion_notify_event", "button_release_event", "figure_leave_event"):
        fig.canvas.mpl_connect(event, mouse)
    slider.on_changed(regrow)
    tools.on_clicked(switch_tool)
    save.on_clicked(finish)
    confirm.on_clicked(finish)
    cancel.on_clicked(lambda _: plt.close(fig))
    redraw()
    interact(fig)
    return accepted


def run_object_removal():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(title="Chọn file")
    root.destroy()
    if not file_path: raise SystemExit

    original = read_image(file_path)
    levels = pixel_levels(original, USE_MEDIAN)
    mask, keep = choose_mask(original, levels)
    restored = restore_parts(original, mask, keep) if mask is not None else None
    if restored is not None:
        show_images((original, mask, restored), ("Ảnh gốc", "Mask đã xác nhận", "Ảnh sau khôi phục"), (13, 5))

    if SHOW_THRESHOLDS:
        gray = pixel_levels(original @ [0.299, 0.587, 0.114], USE_MEDIAN) if original.ndim == 3 else levels
        t = otsu(gray)
        show_images((gray >= t, adaptive_threshold(gray)), (f"Otsu (t = {t})", "Ngưỡng trung bình cục bộ"), (9, 4))

    if plt.get_fignums(): plt.show(block=True)
# endregion

# region 2. Phục chế ảnh cũ
from collections import deque
from heapq import heappop, heappush
from tkinter import messagebox, ttk
import time


def archive_rgb(path):
    image = pixel_levels(read_image(path))
    return np.repeat(image[..., None], 3, axis=2) if image.ndim == 2 else image


def archive_gray(img):
    return np.rint(img @ [0.299, 0.587, 0.114]).astype(np.uint8)


def archive_extreme(values, size, maximum):
    """Giãn hoặc co với phần tử hình đĩa, xét từng dây cung ngang."""
    radius = size // 2
    padded = np.pad(values, radius, mode="edge")
    combine = np.maximum if maximum else np.minimum
    result = values.copy()
    h, w = values.shape
    for dy in range(-radius, radius + 1):
        span = round(np.sqrt(radius**2 - dy**2))
        strip = padded[radius+dy:radius+dy+h, radius-span:radius+span+w]
        for dx in range(2*span+1):
            combine(result, strip[:, dx:dx+w], out=result)
    return result


def mask_scratch(img, threshold, size, dark):
    gray = archive_gray(img)
    smooth = archive_extreme(archive_extreme(gray, size, dark), size, not dark)
    return smooth - gray > threshold if dark else gray - smooth > threshold


def mask_threshold(img, threshold, automatic, bright):
    gray = archive_gray(img)
    above = gray >= otsu(gray) if automatic and gray.min() != gray.max() else gray > (0 if automatic else threshold)
    return above if bright else ~above


def archive_component(mask, point=None):
    """Gán nhãn theo đoạn ngang, nối cả các đoạn chạm chéo ở hàng trước."""
    ids = np.zeros(mask.shape, np.int32)
    parent = [0]
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    previous = []
    for y,row in enumerate(mask):
        runs = np.flatnonzero(np.diff(np.r_[False,row,False])).reshape(-1,2)
        current, j = [], 0
        for left,right in runs:
            while j < len(previous) and previous[j][1] < left: j += 1
            label = len(parent)
            parent.append(label)
            k = j
            while k < len(previous) and previous[k][0] <= right:
                parent[root(previous[k][2])] = label
                k += 1
            ids[y,left:right] = label
            current.append((left,right,label))
        previous = current
    if len(parent)==1: return mask.copy()
    ids = np.asarray([root(i) for i in range(len(parent))])[ids]
    label = ids[point[::-1]] if point is not None else 1+np.bincount(ids.ravel())[1:].argmax()
    return (ids == label) & mask


def archive_refine(raw, opening, close, dilation, select, point):
    mask = raw.astype(bool)
    if opening > 1:
        mask = archive_extreme(archive_extreme(mask, opening, False), opening, True)
    if close > 1:
        mask = archive_extreme(archive_extreme(mask, close, True), close, False)
    if select == "largest" or (select == "click" and point is not None):
        mask = archive_component(mask, point if select == "click" else None)
    return archive_extreme(mask, dilation, True) if dilation > 1 else mask


def mask_watershed(img, rect):
    """Lan hai marker theo thứ tự chênh màu, dùng 256 hàng đợi ưu tiên."""
    x, y, w, h = rect
    rgb = np.pad(img[y:y+h, x:x+w].astype(np.int16), ((1,1),(1,1),(0,0)), mode="edge")
    labels = np.ones(rgb.shape[:2], np.int8)
    labels[1:-1, 1:-1] = 0
    labels[1+3*h//10:1+7*h//10, 1+3*w//10:1+7*w//10] = 2
    edges = np.pad(np.abs(np.diff(rgb, axis=1)).max(2), ((0,0),(0,1))).ravel()
    down = np.pad(np.abs(np.diff(rgb, axis=0)).max(2), ((0,1),(0,0))).ravel()
    width, a = w+2, labels.ravel()
    queues = [deque() for _ in range(256)]
    def neighbors(i):
        return ((i-1, edges[i-1]), (i+1, edges[i]), (i-width, down[i-width]), (i+width, down[i]))
    for i in np.flatnonzero(a == 0):
        costs = [cost for j,cost in neighbors(i) if a[j] > 0]
        if costs:
            queues[min(costs)].append(i)
            a[i] = -2
    p = 0
    while p < 256:
        if not queues[p]:
            p += 1
            continue
        i = queues[p].popleft()
        adj = neighbors(i)
        known = {a[j] for j,_ in adj if a[j] > 0}
        a[i] = known.pop() if len(known) == 1 else -1
        if a[i] > 0:
            for j,cost in adj:
                if a[j] == 0:
                    a[j] = -2
                    queues[cost].append(j)
                    p = min(p, cost)
    mask = np.zeros(img.shape[:2], bool)
    mask[y:y+h, x:x+w] = labels[1:-1, 1:-1] == 2
    return mask


def archive_lab(img):
    rgb = img.astype(np.float32)/255
    linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    xyz = linear @ np.array([[.4124564,.2126729,.0193339],[.3575761,.7151522,.1191920],
                             [.1804375,.0721750,.9503041]]) / [.95047,1,1.08883]
    x,y,z = np.moveaxis(np.where(xyz > (6/29)**3, np.cbrt(xyz), xyz/(3*(6/29)**2)+4/29), -1, 0)
    return np.stack((116*y-16, 500*(x-y), 200*(y-z)), axis=-1).astype(np.float32)


def archive_clusters(data, k):
    """K-Means++ khởi tạo cố định, học tâm trên mẫu rồi gán nhãn cho toàn ảnh."""
    rng = np.random.default_rng(0)
    sample = data[::max(1, (len(data)+15999)//16000)]
    centers = [sample[rng.integers(len(sample))]]
    error = np.full(len(sample), np.inf)
    for _ in range(1, k):
        error = np.minimum(error, ((sample-centers[-1])**2).sum(1))
        if not error.any(): break
        centers.append(sample[rng.choice(len(sample), p=error/error.sum())])
    centers = np.array(centers)
    def assign(rows):
        return np.argmin(np.stack([((rows-c)**2).sum(1) for c in centers]), axis=0)
    for _ in range(20):
        labels = assign(sample)
        updated = np.array([sample[labels==i].mean(0) if (labels==i).any() else c for i,c in enumerate(centers)])
        change = np.abs(updated-centers).max()
        centers = updated
        if change < .2: break
    return np.concatenate([assign(data[i:i+65536]) for i in range(0,len(data),65536)])


def mask_kmeans(img, k, point):
    labels = archive_clusters(archive_lab(img).reshape(-1,3), k).reshape(img.shape[:2])
    return labels == labels[point[::-1]]


def archive_cut(unary_fg, unary_bg, pairs):
    """Lát cắt cực tiểu bằng luồng cực đại trên đồ thị phần dư."""
    n = unary_fg.size
    source, sink = n, n+1
    adj = [[] for _ in range(n+2)]
    ends, caps = [], []
    def edge(i,j,a,b):
        adj[i].append(len(ends))
        adj[j].append(len(ends)+1)
        ends.extend((j,i))
        caps.extend((float(a),float(b)))
    for i,(fg,bg) in enumerate(zip(unary_fg.flat, unary_bg.flat)):
        edge(source,i,bg,0)
        edge(i,sink,fg,0)
    for i,j,weight in pairs: edge(i,j,weight,weight)
    while True:
        level = [-1]*(n+2)
        level[source] = 0
        queue = deque([source])
        while queue:
            u = queue.popleft()
            for e in adj[u]:
                v = ends[e]
                if caps[e] > 1e-8 and level[v] < 0:
                    level[v] = level[u]+1
                    queue.append(v)
        if level[sink] < 0:
            return (np.array(level[:n]) >= 0).reshape(unary_fg.shape)
        cursor, path, u = [0]*(n+2), [], source
        while True:
            if u == sink:
                flow = min(caps[e] for e in path)
                for e in path:
                    caps[e] -= flow
                    caps[e^1] += flow
                u, path = source, []
            elif cursor[u] == len(adj[u]):
                if not path: break
                u = ends[path.pop()^1]
                cursor[u] += 1
            else:
                e = adj[u][cursor[u]]
                if caps[e] > 1e-8 and level[ends[e]] == level[u]+1:
                    path.append(e)
                    u = ends[e]
                else:
                    cursor[u] += 1


def mask_grabcut(img, rect):
    x,y,w,h = rect
    step = max(1, (max(w,h)+95)//96)
    pad = max(3*step, min(w,h)//4)
    y0,x0 = max(0,y-pad),max(0,x-pad)
    colors = img[y0:y+h+pad:step,x0:x+w+pad:step].astype(float)
    rows,cols = np.indices(colors.shape[:2])
    box = (y0+rows*step>=y)&(y0+rows*step<y+h)&(x0+cols*step>=x)&(x0+cols*step<x+w)
    if box.all(): raise ValueError("Hãy chừa một dải nền ngoài khung.")
    ids = np.arange(box.size).reshape(box.shape)
    pairs = []
    for a,b in ((ids[:-1],ids[1:]),(ids[:,:-1],ids[:,1:])):
        diff = ((colors.reshape(-1,3)[a]-colors.reshape(-1,3)[b])**2).sum(2)
        pairs.extend(zip(a.flat,b.flat,(12*np.exp(-diff/max(1,2*diff.mean()))).flat))
    def likelihood(samples):
        cluster = archive_clusters(samples, min(5,len(samples)))
        density = np.zeros(box.shape)
        for i in np.unique(cluster):
            pixels = samples[cluster==i]
            var = pixels.var(0)+16
            density += (len(pixels)/len(samples))*np.exp(-.5*((colors-pixels.mean(0))**2/var).sum(2))/np.sqrt(var.prod())
        return -np.log(np.maximum(density,1e-100))
    fg = box.copy()
    for _ in range(5):
        a,b = likelihood(colors[fg]),likelihood(colors[~fg])
        a[~box], b[~box] = 1e6, 0
        new = archive_cut(a,b,pairs) & box
        if np.array_equal(new,fg) or not new.any():
            fg = new
            break
        fg = new
    result = np.zeros(img.shape[:2],bool)
    result[y:y+h,x:x+w] = fg[(np.arange(y,y+h)-y0)[:,None]//step,(np.arange(x,x+w)-x0)//step]
    return result


def archive_inpaint(img, mask, radius, method):
    missing = np.asarray(mask, bool)
    if missing.all(): raise ValueError("Cần có pixel nền ngoài mặt nạ.")
    if not missing.any(): return img.copy()
    if method == "Ghép mảng":
        return pixel_levels(fill_part(img.astype(np.float32)/255, missing)[0])
    # Fast marching: giải |grad T| = 1 và nhận pixel theo thời điểm sóng tới.
    r = int(radius)
    rgb = np.pad(img.astype(float), ((r,r),(r,r),(0,0)), mode="edge")
    hole = np.pad(missing,r)
    known = np.pad(~missing,r)
    arrival = np.where(known,0.,np.inf)
    yy,xx = np.mgrid[-r:r+1,-r:r+1]
    d2 = yy**2+xx**2
    disk = (d2>0)&(d2<=r*r)
    front = hole & ((np.roll(known,1,0)|np.roll(known,-1,0))|(np.roll(known,1,1)|np.roll(known,-1,1)))
    heap = []
    def offer(y,x):
        a = min((arrival[y+i,x] for i in (-1,1) if known[y+i,x]),default=np.inf)
        b = min((arrival[y,x+i] for i in (-1,1) if known[y,x+i]),default=np.inf)
        t = min(a,b)+1
        if abs(a-b)<1: t = (a+b+np.sqrt(2-(a-b)**2))/2
        if t<arrival[y,x]:
            arrival[y,x] = t
            heappush(heap,(t,y,x))
    for y,x in zip(*np.where(front)): offer(y,x)
    while heap:
        t,y,x = heappop(heap)
        if known[y,x] or t!=arrival[y,x]: continue
        area = np.s_[y-r:y+r+1,x-r:x+r+1]
        valid = disk & known[area]
        dy,dx = yy[valid],xx[valid]
        qy,qx = y+dy,x+dx
        def gradient(arr, axis):
            ay,ax = (1,0) if axis==0 else (0,1)
            yp,ym = (qy+ay).clip(0,known.shape[0]-1),(qy-ay).clip(0,known.shape[0]-1)
            xp,xm = (qx+ax).clip(0,known.shape[1]-1),(qx-ax).clip(0,known.shape[1]-1)
            plus,minus = known[yp,xp],known[ym,xm]
            up = arr[np.where(plus,yp,qy),np.where(plus,xp,qx)]
            down = arr[np.where(minus,ym,qy),np.where(minus,xm,qx)]
            return (up-down)/np.maximum(1,plus.astype(int)+minus)[:,None]
        dxcol,dycol = dx[:,None],dy[:,None]
        gx,gy = gradient(rgb,1),gradient(rgb,0)
        if method == "Telea":
            gy_t,gx_t = np.array([np.where(known[y-1:y+2,x],arrival[y-1:y+2,x],t)[[2,0]],
                                   np.where(known[y,x-1:x+2],arrival[y,x-1:x+2],t)[[2,0]]]) @ [.5,-.5]
            weight = (np.abs(dx*gx_t+dy*gy_t)+1e-4)/(d2[valid]**1.5*(1+abs(t-arrival[qy,qx])))
            value = rgb[qy,qx]-gx*dxcol-gy*dycol
        else:  # Khởi tạo theo tiếp tuyến đường đồng mức trước khi truyền Laplacian.
            gxx,gyy = gx.mean(1),gy.mean(1)
            alignment = abs(dx*gyy-dy*gxx)/(np.sqrt(d2[valid])*np.hypot(gxx,gyy)+1e-6)
            weight = (.05+alignment**2)/d2[valid]
            value = rgb[qy,qx]
        rgb[y,x] = np.average(value,axis=0,weights=weight).clip(0,255)
        known[y,x] = True
        for a,b in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
            if hole[a,b] and not known[a,b]: offer(a,b)
    restored = rgb[r:-r,r:-r]
    if method == "Navier-Stokes":
        # Truyền độ trơn (Laplacian) theo đường đồng mức, chỉ cập nhật bên trong mask.
        y,x = np.where(missing)
        roi = np.s_[max(0,y.min()-2):y.max()+3,max(0,x.min()-2):x.max()+3]
        local = restored[roi]
        inside = missing[roi]
        def derivatives(field):
            padded = np.pad(field,((1,1),(1,1),(0,0)),mode="edge")
            l,r = padded[1:-1,:-2],padded[1:-1,2:]
            u,d = padded[:-2,1:-1],padded[2:,1:-1]
            return (r-l)/2,(d-u)/2,l+r+u+d-4*field
        for _ in range(8*radius):
            gx,gy,lap = derivatives(local)
            lx,ly,_ = derivatives(lap)
            transport = (gx*ly-gy*lx)/(np.hypot(gx,gy)+1)
            local[inside] += (.05*transport+.1*lap)[inside].clip(-2,2)
    return np.rint(restored).clip(0,255).astype(np.uint8)


def denoise(img, median_k=3, h=7):
    if median_k == 3:
        img = pixel_levels(img.astype(np.float32)/255, True)
    elif median_k > 1:
        padded = np.pad(img, ((median_k//2,median_k//2),)*2+((0,0),), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded,(median_k,median_k),axis=(0,1))
        img = np.stack([np.median(row,axis=(-2,-1)) for row in windows]).astype(np.uint8)
    if h <= 0: return img.copy()
    # Non-local means: so cửa sổ 7x7 ở các độ dịch trong vùng tìm kiếm.
    a = img.astype(np.float32)
    H,W = a.shape[:2]
    search = min(10,min(H,W)-1)
    pad = np.pad(a,((search,search),(search,search),(0,0)),mode="edge")
    accum, total = a.copy(), np.ones((H,W),np.float32)
    for dy in range(-search,search+1):
        for dx in range(-search,search+1):
            if dy==dx==0: continue
            b = pad[search+dy:search+dy+H,search+dx:search+dx+W]
            dist = local_mean(((a-b)**2).mean(2),3)
            weight = np.exp(-dist/h**2).astype(np.float32)
            accum += weight[...,None]*b
            total += weight
    return np.rint(accum/total[...,None]).clip(0,255).astype(np.uint8)


def archive_clahe(gray, clip):
    H,W = gray.shape
    th,tw = max(1,(H+7)//8),max(1,(W+7)//8)
    tiles = np.pad(gray,((0,8*th-H),(0,8*tw-W)),mode="edge").reshape(8,th,8,tw)
    maps = np.empty((8,8,256))
    for y,x in np.ndindex(8,8):
        hist = np.bincount(tiles[y,:,x,:].ravel(),minlength=256)
        hist = np.minimum(hist,max(1,int(clip*th*tw/256)))
        excess = th*tw-hist.sum()
        hist += excess//256
        rem = excess%256
        if rem: hist[np.arange(rem)*256//rem] += 1
        maps[y,x] = hist.cumsum()*255/(th*tw)
    y,x = np.ogrid[:H,:W]
    fy,fx = ((y+.5)/th-.5).clip(0,7),((x+.5)/tw-.5).clip(0,7)
    iy,ix = fy.astype(int),fx.astype(int)
    wy,wx = fy-iy,fx-ix
    return sum((wy if dy else 1-wy)*(wx if dx else 1-wx)*maps[(iy+dy).clip(0,7),(ix+dx).clip(0,7),gray]
               for dy,dx in np.ndindex(2,2))


def enhance(img, clip=2., gamma=1., alpha=.4):
    gray = archive_gray(img)
    lum = archive_clahe(gray,clip) if clip>0 else gray.astype(float)
    delta = 255*(lum/255)**gamma-gray
    out = (img+delta[...,None]).clip(0,255)
    if alpha:
        kernel = np.exp(-np.arange(-3,4)**2/2)
        kernel /= kernel.sum()
        blur = out
        for axis in (0,1):
            p = np.pad(blur.swapaxes(0,axis),((3,3),(0,0),(0,0)),mode="edge")
            blur = sum(w*p[i:i+out.shape[axis]] for i,w in enumerate(kernel)).swapaxes(0,axis)
        out += alpha*(out-blur)
    return np.rint(out).clip(0,255).astype(np.uint8)


def evaluate(reference, result):
    if reference.shape != result.shape: raise ValueError("Hai ảnh phải cùng kích thước.")
    a,b = reference.astype(float),result.astype(float)
    mse = ((a-b)**2).mean()
    side = min(7,*a.shape[:2])
    if side%2 == 0: side -= 1
    def mean(v): return box_sum(v,side)/side**2
    scale = side**2/max(1,side**2-1)
    scores = []
    for x,y in zip(a.transpose(2,0,1),b.transpose(2,0,1)):
        u,v = mean(x),mean(y)
        vx,vy,cov = scale*(mean(x*x)-u*u),scale*(mean(y*y)-v*v),scale*(mean(x*y)-u*v)
        scores.append(((2*u*v+2.55**2)*(2*cov+7.65**2)/((u*u+v*v+2.55**2)*(vx+vy+7.65**2))).mean())
    return (np.inf if mse==0 else 10*np.log10(255**2/mse)), float(np.mean(scores))


MODES = ["Top-Hat (xước sáng)", "Black-Hat (xước tối)", "Phân ngưỡng", "Region Growing",
         "Watershed", "K-Means", "GrabCut", "Chỉ dùng cọ vẽ"]
VIEW_W, VIEW_H = 480, 680


class ArchiveApp:
    def __init__(self, root):
        self.root = root
        root.title("Phục chế ảnh tư liệu cũ - Nhóm 26")
        self.original = self.current = self.preview = None
        self.brush = self.raw = self.clean = None
        self.point = self.rect = self.drag_start = None
        self.undo_stack, self.redo_stack = [], []
        self.job = None
        self.auto_job = None
        self.scale = 1.0
        self._build()

    def _build(self):
        top = ttk.Frame(self.root)
        top.pack(side="top", fill="x")
        for text, cmd in [("Mở ảnh", self.open), ("Lưu ảnh", self.save), ("Hoàn tác", self.undo),
                          ("Làm lại", self.redo), ("Ảnh gốc (Reset)", self.reset),
                          ("PSNR / SSIM", self.metrics)]:
            ttk.Button(top, text=text, command=cmd).pack(side="left", padx=2, pady=2)

        self.auto_on_open = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Tự phục chế khi mở ảnh", variable=self.auto_on_open).pack(side="left", padx=6)

        self.status = tk.StringVar(value="Hãy mở một ảnh.")
        ttk.Label(self.root, textvariable=self.status, relief="sunken").pack(side="bottom", fill="x")

        side = ttk.Frame(self.root, padding=4)
        side.pack(side="left", fill="y")
        self.mode = tk.StringVar(value=MODES[0])
        self.select = tk.StringVar(value="all")
        self.tool = tk.StringVar(value="brush")
        self.method = tk.StringVar(value="Telea")
        self.otsu, self.bright = tk.BooleanVar(), tk.BooleanVar()
        self.show = tk.StringVar(value="Mặt nạ sạch")

        ttk.Label(side, text="1. Phân đoạn").pack(anchor="w")
        box = ttk.Combobox(side, textvariable=self.mode, values=MODES, state="readonly")
        box.pack(fill="x")
        box.bind("<<ComboboxSelected>>", lambda e: self.make_mask())
        ttk.Checkbutton(side, text="Dùng Otsu", variable=self.otsu, command=self.make_mask).pack(anchor="w")
        ttk.Checkbutton(side, text="Vật thể sáng hơn nền", variable=self.bright,
                        command=self.make_mask).pack(anchor="w")

        row = ttk.Frame(side)
        row.pack(fill="x")
        for text, val in [("Cọ", "brush"), ("Tẩy", "erase"), ("Chấm", "point"), ("Khung", "rect")]:
            ttk.Radiobutton(row, text=text, value=val, variable=self.tool).pack(side="left")

        self.s = {}
        self._slider(side, "brush", "Bán kính cọ", 1, 40, 8, None)
        self._slider(side, "t", "Ngưỡng T", 0, 255, 75, self.make_mask)
        self._slider(side, "tk", "Kernel Top/Black-Hat", 3, 51, 13, self.make_mask)
        self._slider(side, "tol", "Dung sai Region Growing", 1, 80, 20, self.make_mask)
        self._slider(side, "k", "Số cụm K-Means", 2, 8, 4, self.make_mask)

        ttk.Label(side, text="2. Hình thái học").pack(anchor="w")
        self._slider(side, "open", "Opening (1 = tắt)", 1, 15, 3, self.refine)
        self._slider(side, "close", "Closing (1 = tắt)", 1, 21, 5, self.refine)
        self._slider(side, "dilate", "Dilation (1 = tắt)", 1, 15, 5, self.refine)
        row = ttk.Frame(side)
        row.pack(fill="x")
        for text, val in [("Tất cả", "all"), ("Lớn nhất", "largest"), ("Vùng chấm", "click")]:
            ttk.Radiobutton(row, text=text, value=val, variable=self.select,
                            command=self.refine).pack(side="left")
        view = ttk.Combobox(side, textvariable=self.show, state="readonly",
                            values=["Mặt nạ sạch", "Mặt nạ thô", "Không hiện"])
        view.pack(fill="x")
        view.bind("<<ComboboxSelected>>", lambda e: self.render())

        side2 = ttk.Frame(self.root, padding=4)
        side2.pack(side="right", fill="y")
        ttk.Label(side2, text="3. Inpainting").pack(anchor="w")
        row = ttk.Frame(side2)
        row.pack(fill="x")
        for val in ("Telea", "Navier-Stokes", "Ghép mảng"):
            ttk.Radiobutton(row, text=val, value=val, variable=self.method).pack(side="left")
        self._slider(side2, "radius", "Bán kính R", 1, 10, 3, None)
        ttk.Button(side2, text="Xóa vùng mặt nạ", command=self.do_inpaint).pack(fill="x")
        ttk.Button(side2, text="Xóa mặt nạ / cọ", command=self.clear_mask).pack(fill="x")

        ttk.Label(side2, text="4. Khử nhiễu").pack(anchor="w", pady=(10, 0))
        self._slider(side2, "median", "Median (1 = tắt)", 1, 7, 3, self.make_preview)
        self._slider(side2, "h", "NLM h (0 = tắt)", 0, 12, 7, self.make_preview)
        ttk.Label(side2, text="5. Tăng cường").pack(anchor="w", pady=(10, 0))
        self._slider(side2, "clip", "CLAHE clipLimit x10", 0, 50, 20, self.make_preview)
        self._slider(side2, "gamma", "Gamma x100", 40, 200, 100, self.make_preview)
        self._slider(side2, "alpha", "Độ nét alpha x10", 0, 8, 4, self.make_preview)
        ttk.Button(side2, text="Áp dụng bước 4 + 5", command=self.apply_preview).pack(fill="x")

        center = ttk.Frame(self.root)
        center.pack(fill="both", expand=True)
        self.left = tk.Canvas(center, width=VIEW_W, height=VIEW_H, bg="#333")
        self.right = tk.Canvas(center, width=VIEW_W, height=VIEW_H, bg="#333")
        self.left.pack(side="left")
        self.right.pack(side="left", padx=(4, 0))
        self.left.bind("<ButtonPress-1>", self.press)
        self.left.bind("<B1-Motion>", self.motion)
        self.left.bind("<ButtonRelease-1>", self.release)

    def _slider(self, parent, key, label, lo, hi, value, callback):
        var = tk.IntVar(value=value)
        self.s[key] = var
        cmd = (lambda _v: self.later(callback)) if callback else None
        tk.Scale(parent, label=label, from_=lo, to=hi, orient="horizontal", variable=var,
                 command=cmd, length=200).pack(fill="x")

    def later(self, func):
        if self.job:
            self.root.after_cancel(self.job)
        self.job = self.root.after(300, func)

    def val(self, key):
        return self.s[key].get()

    def odd(self, key):
        v = self.val(key)
        return v if v % 2 else v + 1

    def open(self):
        path = filedialog.askopenfilename(filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp")])
        if path:
            self.load(path)

    def load(self, path):
        try:
            self.original = archive_rgb(path)
        except (OSError, ValueError) as e:
            messagebox.showerror("Lỗi", str(e))
            return
        h, w = self.original.shape[:2]
        self.scale = min(VIEW_W / w, VIEW_H / h, 1.0)
        self.current = self.original.copy()
        self.undo_stack, self.redo_stack = [], []
        self.clear_mask()
        self.status.set(f"{Path(path).name}  {w}x{h}")
        if self.auto_on_open.get():
            if self.auto_job:
                self.root.after_cancel(self.auto_job)
            self.auto_job = self.root.after(200, lambda: auto_restore_archive(self))

    def save(self):
        if self.current is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("JPG", "*.jpg"), ("BMP", "*.bmp")])
        if path:
            try:
                plt.imsave(path, self.current)
            except (OSError, ValueError) as error:
                messagebox.showerror("Lỗi lưu ảnh", str(error))

    def metrics(self):
        if self.current is None:
            return
        path = filedialog.askopenfilename(title="Chọn ảnh chuẩn (Ground Truth)")
        if not path:
            return
        try:
            psnr, ssim = evaluate(archive_rgb(path), self.current)
            messagebox.showinfo("Đánh giá", f"PSNR = {psnr:.2f} dB\nSSIM = {ssim:.4f}")
        except (OSError, ValueError, ImportError) as e:
            messagebox.showerror("Lỗi", str(e))

    def commit(self, new_image, message):
        self.undo_stack.append(self.current)
        self.redo_stack = []
        self.current = new_image
        self.clear_mask()
        self.status.set(message)

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(self.current)
            self.current = self.undo_stack.pop()
            self.clear_mask()

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(self.current)
            self.current = self.redo_stack.pop()
            self.clear_mask()

    def reset(self):
        if self.original is not None:
            self.commit(self.original.copy(), "Đã trở về ảnh gốc.")

    def clear_mask(self):
        if self.current is None:
            return
        self.brush = np.zeros(self.current.shape[:2], np.int8)
        self.raw = self.brush > 0
        self.clean = self.raw.copy()
        self.point = self.rect = self.preview = None
        self.render()

    def to_image(self, e):
        h, w = self.current.shape[:2]
        return (min(max(int(e.x / self.scale), 0), w - 1),
                min(max(int(e.y / self.scale), 0), h - 1))

    def press(self, e):
        if self.current is None:
            return
        self.drag_start = self.to_image(e)
        if self.tool.get() in ("brush", "erase"):
            self.paint(e)
        elif self.tool.get() == "point":
            self.point = self.drag_start
            if self.mode.get() in ("Region Growing", "K-Means"):
                self.make_mask()
            else:
                self.refine()

    def motion(self, e):
        if self.current is None:
            return
        if self.tool.get() in ("brush", "erase"):
            self.paint(e)
        elif self.tool.get() == "rect":
            self.left.delete("rubber")
            x, y = (v * self.scale for v in self.drag_start)
            self.left.create_rectangle(x, y, e.x, e.y, outline="yellow", tags="rubber")

    def release(self, e):
        if self.current is None:
            return
        if self.tool.get() == "rect":
            (x1, y1), (x2, y2) = self.drag_start, self.to_image(e)
            if abs(x2 - x1) > 5 and abs(y2 - y1) > 5:
                self.rect = (min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
                self.make_mask()
        elif self.tool.get() in ("brush", "erase"):
            self.refine()

    def paint(self, e):
        p, r = self.to_image(e), self.val("brush")
        value = 1 if self.tool.get() == "brush" else -1
        for layer, ink in ((self.brush, value), (self.raw, value > 0)):
            brush_stroke(layer, self.drag_start[::-1], p[::-1], r, ink)
        self.drag_start = p
        x, y, rr = p[0] * self.scale, p[1] * self.scale, r * self.scale
        color = "red" if self.tool.get() == "brush" else "white"
        self.left.create_oval(x - rr, y - rr, x + rr, y + rr, fill=color, outline="")

    def make_mask(self):
        if self.current is None:
            return
        start, img, mode = time.time(), self.current, self.mode.get()
        auto = np.zeros(img.shape[:2], bool)
        if mode.startswith(("Top-Hat", "Black-Hat")):
            auto = mask_scratch(img, self.val("t"), self.odd("tk"), mode.startswith("Black"))
        elif mode == "Phân ngưỡng":
            auto = mask_threshold(img, self.val("t"), self.otsu.get(), self.bright.get())
        elif mode in ("Region Growing", "K-Means"):
            if self.point is None:
                self.status.set("Chọn công cụ 'Chấm' rồi click vào vùng cần xóa.")
            elif mode == "K-Means":
                auto = mask_kmeans(img, self.val("k"), self.point)
            else:
                auto = region_growing(img, self.point[::-1], self.val("tol"))
        elif mode in ("Watershed", "GrabCut"):
            if self.rect is None:
                self.status.set("Chọn công cụ 'Khung' rồi kéo quanh vật thể.")
            else:
                try:
                    auto = (mask_watershed if mode == "Watershed" else mask_grabcut)(img, self.rect)
                except ValueError as error:
                    self.status.set(str(error))
                    return
        self.raw = (auto | (self.brush > 0)) & (self.brush >= 0)
        self.refine()
        if auto.any():
            self.status.set(f"Tạo mặt nạ: {(time.time() - start) * 1000:.0f} ms")

    def refine(self):
        if self.current is None:
            return
        self.clean = archive_refine(self.raw, self.odd("open"), self.odd("close"),
                                 self.odd("dilate"), self.select.get(), self.point)
        self.preview = None
        self.render()

    def do_inpaint(self):
        if self.current is None or not self.clean.any():
            self.status.set("Mặt nạ đang trống.")
            return
        start = time.time()
        try:
            out = archive_inpaint(self.current, self.clean, self.val("radius"), self.method.get())
        except ValueError as error:
            self.status.set(str(error))
            return
        self.commit(out, f"Inpainting {self.method.get()}: {(time.time() - start) * 1000:.0f} ms")

    def make_preview(self):
        if self.current is None:
            return
        start = time.time()
        out = denoise(self.current, 1 if self.val("median") < 3 else self.odd("median"), self.val("h"))
        self.preview = enhance(out, self.val("clip") / 10, self.val("gamma") / 100,
                               self.val("alpha") / 10)
        self.render()
        self.status.set(f"Xem trước bước 4 + 5: {time.time() - start:.2f} giây")

    def apply_preview(self):
        if self.current is None:
            return
        if self.preview is None:
            self.make_preview()
        self.commit(self.preview, "Đã khử nhiễu và tăng cường.")

    def photo(self, img):
        h, w = img.shape[:2]
        rows = (np.arange(max(1,round(h*self.scale)))/self.scale).astype(int).clip(0,h-1)
        cols = (np.arange(max(1,round(w*self.scale)))/self.scale).astype(int).clip(0,w-1)
        data = img[rows[:,None],cols]
        header = f"P6\n{len(cols)} {len(rows)}\n255\n".encode("ascii")
        return tk.PhotoImage(data=header+data.tobytes(), format="PPM")

    def render(self):
        mask = {"Mặt nạ sạch": self.clean, "Mặt nạ thô": self.raw}.get(self.show.get())
        has_mask = mask is not None and mask.any()
        left = (self.current if has_mask else self.original).copy()
        if has_mask:
            sel = mask > 0
            left[sel] = (0.4 * left[sel] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
        result = self.preview if self.preview is not None else self.current
        self.images = (self.photo(left), self.photo(result))
        for canvas, image in zip((self.left, self.right), self.images):
            canvas.delete("all")
            canvas.create_image(0, 0, anchor="nw", image=image)


def run_archive():
    root = tk.Tk()
    app = ArchiveApp(root)
    default = Path(__file__).with_name("anh_cu.png")
    if default.is_file(): app.load(str(default))
    root.mainloop()
# endregion

# region 3. Tự động chỉnh tham số theo ảnh
def _estimate_noise_sigma(gray):
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    f = gray.astype(np.float32)
    resp = (
        f[:-2, :-2] - 2.0 * f[:-2, 1:-1] + f[:-2, 2:]
        - 2.0 * f[1:-1, :-2] + 4.0 * f[1:-1, 1:-1] - 2.0 * f[1:-1, 2:]
        + f[2:, :-2] - 2.0 * f[2:, 1:-1] + f[2:, 2:]
    )
    grad = np.abs(f[1:-1, 2:] - f[1:-1, :-2]) + np.abs(f[2:, 1:-1] - f[:-2, 1:-1])
    flat = grad <= float(np.percentile(grad, 50))
    vals = np.abs(resp[flat]) if np.any(flat) else np.abs(resp)
    return float(np.mean(vals) * np.sqrt(0.5 * np.pi) / 6.0)


def _estimate_impulse_ratio(gray):
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    ch, cw = min(h, 512), min(w, 512)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    crop = gray[y0:y0 + ch, x0:x0 + cw]
    med = pixel_levels(crop.astype(np.float32) / 255.0, use_median=True)
    diff = np.abs(crop.astype(np.int16) - med.astype(np.int16))
    return float(np.mean(diff > 35))


def _select_scratch_roi(gray, max_side=512):
    h, w = gray.shape
    if h <= max_side and w <= max_side:
        return gray
    bh, bw = max(1, h // 4), max(1, w // 4)
    best_score, best_cy, best_cx = -1.0, h // 2, w // 2
    for r in range(0, h, bh):
        for c in range(0, w, bw):
            block = gray[r:r + bh, c:c + bw].astype(np.float32)
            if block.shape[0] < 3 or block.shape[1] < 3:
                continue
            lap = (
                block[:-2, 1:-1] + block[2:, 1:-1]
                + block[1:-1, :-2] + block[1:-1, 2:]
                - 4.0 * block[1:-1, 1:-1]
            )
            sc = float(np.percentile(np.abs(lap), 98))
            if sc > best_score:
                best_score = sc
                best_cy = r + block.shape[0] // 2
                best_cx = c + block.shape[1] // 2
    ch, cw = min(h, max_side), min(w, max_side)
    y0 = max(0, min(h - ch, best_cy - ch // 2))
    x0 = max(0, min(w - cw, best_cx - cw // 2))
    return gray[y0:y0 + ch, x0:x0 + cw]


def _scratch_response(gray, size, dark):
    smooth = archive_extreme(archive_extreme(gray, size, dark), size, not dark)
    diff = (
        smooth.astype(np.int16) - gray.astype(np.int16)
        if dark
        else gray.astype(np.int16) - smooth.astype(np.int16)
    )
    return np.clip(diff, 0, 255).astype(np.uint8)


def _component_areas(mask):
    mask = np.asarray(mask, bool)
    if not mask.any():
        return np.empty(0, dtype=np.int32)
    parent, sizes = [0], [0]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    previous = []
    for row in mask:
        runs = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
        current, j = [], 0
        for left, right in runs:
            while j < len(previous) and previous[j][1] < left:
                j += 1
            label = len(parent)
            parent.append(label)
            sizes.append(int(right - left))
            k = j
            while k < len(previous) and previous[k][0] <= right:
                rk, rl = root(previous[k][2]), root(label)
                if rk != rl:
                    parent[rk] = rl
                    sizes[rl] += sizes[rk]
                    sizes[rk] = 0
                k += 1
            current.append((left, right, label))
        previous = current
    return np.array([sizes[i] for i in range(1, len(parent)) if parent[i] == i], dtype=np.int32)


def _auto_pick_k(img):
    lab = archive_lab(img).reshape(-1, 3)
    rng = np.random.default_rng(0)
    if lab.shape[0] > 2000:
        sample = lab[rng.choice(lab.shape[0], size=2000, replace=False)]
    else:
        sample = lab
    prev_inertia, best_k = None, 3
    for cand_k in (2, 3, 4, 5, 6):
        if cand_k >= sample.shape[0]:
            break
        labels = archive_clusters(sample, cand_k)
        inertia = 0.0
        for lbl in np.unique(labels):
            pts = sample[labels == lbl]
            inertia += float(np.sum((pts - pts.mean(axis=0)) ** 2))
        if prev_inertia is not None and prev_inertia > 1e-6:
            if (prev_inertia - inertia) / prev_inertia < 0.22:
                break
        best_k = cand_k
        prev_inertia = inertia
    return best_k


def auto_params_object_removal(image):
    levels = pixel_levels(image, use_median=False)
    gray = archive_gray(levels) if levels.ndim == 3 else levels
    sigma = _estimate_noise_sigma(gray)
    impulse = _estimate_impulse_ratio(gray)
    use_median = bool(impulse > 0.008 or sigma > 9.0)
    levels_clean = pixel_levels(image, use_median=True) if use_median else levels

    _, score, t = subject_map(levels_clean)
    expansion = 128 + round(0.45 * t) if np.median(score) < 0.2 * t else 128
    if t < 45:
        expansion -= 12
    expansion = int(np.clip(expansion, 64, 220))

    raw_size = max(11, min(51, int(round(min(gray.shape) / 30.0))))
    adaptive_size = raw_size if raw_size % 2 else raw_size + 1
    adaptive_c = int(np.clip(round(2.0 + 0.4 * sigma), 2, 12))
    delta = int(np.clip(round(10.0 + 2.5 * sigma), 10, 50))

    return {
        "use_median": use_median,
        "adaptive_size": adaptive_size,
        "adaptive_c": adaptive_c,
        "delta": delta,
        "expansion": expansion,
        "noise_sigma": sigma,
        "impulse_ratio": impulse,
    }


def auto_params_archive(img):
    rgb = np.repeat(img[..., None], 3, axis=2) if img.ndim == 2 else img
    h, w = rgb.shape[:2]
    gray = archive_gray(rgb)
    sigma = _estimate_noise_sigma(gray)
    impulse = _estimate_impulse_ratio(gray)
    roi = _select_scratch_roi(gray, max_side=512)

    best_score, best_mode, best_k, best_resp = -1.0, "Top-Hat (xước sáng)", 13, None
    for cand_mode, is_dark in (("Top-Hat (xước sáng)", False), ("Black-Hat (xước tối)", True)):
        for cand_k in (7, 13, 19):
            resp = _scratch_response(roi, cand_k, is_dark)
            p995 = float(np.percentile(resp, 99.5))
            p90 = float(np.percentile(resp, 90.0))
            sc = (p995 - p90) / (p90 + 10.0)
            if sc > best_score:
                best_score = sc
                best_mode = cand_mode
                best_k = cand_k
                best_resp = resp

    med_r = float(np.median(best_resp))
    mad_r = float(np.median(np.abs(best_resp.astype(np.float32) - med_r)))
    t_val = int(
        np.clip(
            round(max(float(otsu(best_resp)), med_r + 3.5 * 1.4826 * mad_r, 25.0)),
            25,
            220,
        )
    )
    raw_mask = best_resp > t_val
    areas = _component_areas(raw_mask)
    tiny_ratio = float(np.sum(areas < 15)) / max(1, len(areas)) if len(areas) else 0.0
    open_k = 3 if tiny_ratio > 0.35 else 1
    close_k = 5 if len(areas) > 15 else 3

    half_w = 0
    if raw_mask.any():
        cur = raw_mask.copy()
        total_px = int(np.count_nonzero(cur))
        for step in range(1, 9):
            cur = archive_extreme(cur, 3, False)
            half_w = step
            if int(np.count_nonzero(cur)) <= total_px * 0.1:
                break

    dilate_k = 3 if half_w <= 2 else 5
    radius = int(np.clip(half_w + 1, 2, 8))
    method = "Telea" if half_w <= 3 else "Navier-Stokes"

    median_k = 5 if impulse > 0.04 else (3 if impulse > 0.008 else 1)
    h_val = 0 if sigma < 1.5 else int(np.clip(round(sigma * (0.85 if median_k == 1 else 0.7)), 2, 12))
    tol_val = int(np.clip(round(10.0 + 2.5 * sigma), 10, 50))
    kmeans_k = _auto_pick_k(rgb)

    gray_med = float(np.median(gray))
    bright = (float(np.percentile(gray, 95)) - gray_med) > (gray_med - float(np.percentile(gray, 5)))
    std_l = float(np.std(gray))
    use_otsu = bool(std_l >= 25.0)

    mean_l = float(np.clip(np.mean(gray.astype(np.float32) / 255.0), 0.05, 0.95))
    raw_gamma = np.log(0.5) / np.log(mean_l)
    gamma_val = int(np.clip(round((0.65 + 0.35 * raw_gamma) * 100.0), 75, 135))
    clip_val = int(np.clip(round((3.2 - std_l / 35.0 - max(0.0, sigma - 4.0) * 0.1) * 10.0), 8, 35))

    gf = gray.astype(np.float32)
    lap_std = (
        float(np.std(gf[:-2, 1:-1] + gf[2:, 1:-1] + gf[1:-1, :-2] + gf[1:-1, 2:] - 4.0 * gf[1:-1, 1:-1]))
        if h >= 3 and w >= 3
        else 0.0
    )
    if sigma > 8.0:
        alpha_val = 2
    elif lap_std < 18.0:
        alpha_val = 6
    elif lap_std < 35.0:
        alpha_val = 4
    else:
        alpha_val = 2

    return {
        "mode": best_mode,
        "otsu": use_otsu,
        "bright": bright,
        "select": "all",
        "method": method,
        "t": t_val,
        "tk": best_k,
        "tol": tol_val,
        "k": kmeans_k,
        "open": open_k,
        "close": close_k,
        "dilate": dilate_k,
        "radius": radius,
        "median": median_k,
        "h": h_val,
        "clip": clip_val,
        "gamma": gamma_val,
        "alpha": alpha_val,
        "noise_sigma": sigma,
        "impulse_ratio": impulse,
    }


def _pair_score(reference, result):
    psnr, ssim = evaluate(reference, result)
    return (100.0 + 20.0 * ssim) if np.isinf(psnr) else float(psnr + 20.0 * ssim)


def auto_optimize_archive_with_gt(img, reference, mask=None, method="Telea"):
    if img.shape != reference.shape:
        raise ValueError("Hai ảnh phải cùng kích thước.")
    h, w = img.shape[:2]
    best_radius, img_base = 3, img

    if mask is not None:
        mask_b = np.asarray(mask, bool)
        if mask_b.any() and not mask_b.all():
            ys, xs = np.nonzero(mask_b)
            pad = 16
            y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
            x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
            sub_img, sub_ref, sub_mask = img[y0:y1, x0:x1], reference[y0:y1, x0:x1], mask_b[y0:y1, x0:x1]
            if sub_mask.any() and not sub_mask.all():
                best_r_score = -np.inf
                for r in (2, 3, 5, 7):
                    sc = _pair_score(sub_ref, archive_inpaint(sub_img, sub_mask, r, method))
                    if sc > best_r_score:
                        best_r_score, best_radius = sc, r
            img_base = archive_inpaint(img, mask_b, best_radius, method)

    ch, cw = min(h, 160), min(w, 160)
    cy0, cx0 = (h - ch) // 2, (w - cw) // 2
    crop_in = img_base[cy0:cy0 + ch, cx0:cx0 + cw]
    crop_ref = reference[cy0:cy0 + ch, cx0:cx0 + cw]

    best_median, best_score = 1, -np.inf
    for mk in (1, 3, 5):
        cand = denoise(crop_in, mk, 0)
        sc = _pair_score(crop_ref, cand)
        if sc > best_score:
            best_score, best_median = sc, mk

    best_h, best_den = 0, denoise(crop_in, best_median, 0)
    for hv in (0, 3, 5, 7, 10, 12):
        cand = denoise(crop_in, best_median, hv)
        sc = _pair_score(crop_ref, cand)
        if sc > best_score:
            best_score, best_h, best_den = sc, hv, cand

    best_clip = 0
    for cv in (0, 10, 15, 20, 25, 30, 40):
        sc = _pair_score(crop_ref, enhance(best_den, cv / 10.0, 1.0, 0.0))
        if sc > best_score:
            best_score, best_clip = sc, cv

    best_gamma = 100
    for gv in (70, 85, 100, 115, 130, 150):
        sc = _pair_score(crop_ref, enhance(best_den, best_clip / 10.0, gv / 100.0, 0.0))
        if sc > best_score:
            best_score, best_gamma = sc, gv

    best_alpha = 0
    for av in (0, 2, 4, 6, 8):
        sc = _pair_score(crop_ref, enhance(best_den, best_clip / 10.0, best_gamma / 100.0, av / 10.0))
        if sc > best_score:
            best_score, best_alpha = sc, av

    return {
        "radius": best_radius,
        "median": best_median,
        "h": best_h,
        "clip": best_clip,
        "gamma": best_gamma,
        "alpha": best_alpha,
        "score": best_score,
    }


def apply_auto_params_archive(app):
    if app.current is None:
        return None
    start = time.time()
    params = auto_params_archive(app.current)
    app.mode.set(params["mode"])
    app.otsu.set(params["otsu"])
    app.bright.set(params["bright"])
    app.select.set(params["select"])
    app.method.set(params["method"])
    for key in ("t", "tk", "tol", "k", "open", "close", "dilate", "radius", "median", "h", "clip", "gamma", "alpha"):
        app.s[key].set(params[key])
    if app.job:
        app.root.after_cancel(app.job)
        app.job = None
    app.make_mask()
    app.make_preview()
    app.status.set(
        f"Tự tối ưu ({time.time() - start:.2f}s) | sigma={params['noise_sigma']:.2f}, "
        f"T={params['t']}, k={params['tk']}, R={params['radius']}, "
        f"median={params['median']}, h={params['h']}, clip={params['clip'] / 10:.1f}, "
        f"gamma={params['gamma'] / 100:.2f}, alpha={params['alpha'] / 10:.1f}"
    )
    return params


def apply_auto_params_archive_gt(app):
    if app.current is None:
        return None
    path = filedialog.askopenfilename(title="Chọn ảnh chuẩn (Ground Truth)")
    if not path:
        return None
    try:
        ref = archive_rgb(path)
        start = time.time()
        params = auto_optimize_archive_with_gt(
            app.current,
            ref,
            mask=app.clean if app.clean is not None and app.clean.any() else None,
            method=app.method.get(),
        )
    except (OSError, ValueError) as e:
        messagebox.showerror("Lỗi", str(e))
        return None
    for key in ("radius", "median", "h", "clip", "gamma", "alpha"):
        app.s[key].set(params[key])
    if app.job:
        app.root.after_cancel(app.job)
        app.job = None
    app.make_preview()
    elapsed = time.time() - start
    app.status.set(f"Đã tối ưu theo ảnh chuẩn ({elapsed:.2f}s).")
    messagebox.showinfo(
        "Tối ưu (GT)",
        f"Hoàn tất sau {elapsed:.2f}s\n"
        f"radius={params['radius']}, median={params['median']}, h={params['h']}\n"
        f"clip={params['clip'] / 10:.1f}, gamma={params['gamma'] / 100:.2f}, alpha={params['alpha'] / 10:.1f}",
    )
    return params


MAX_SCRATCH_RATIO = 0.05  # Mặt nạ lớn hơn 5% ảnh thường là bắt nhầm chi tiết thật.


def _set_archive_params(app, params, keys):
    for key in keys:
        app.s[key].set(params[key])


def _cancel_slider_jobs(app):
    """Thanh trượt đổi giá trị sẽ tự hẹn chạy lại; hủy để không xử lý hai lần."""
    app.root.update_idletasks()
    if app.job:
        app.root.after_cancel(app.job)
        app.job = None


def _blobs(mask):
    """Trả về tọa độ (ys, xs) của từng vùng liên thông 8 hướng."""
    todo = set(zip(*(v.tolist() for v in np.nonzero(mask))))
    while todo:
        stack = [todo.pop()]
        pixels = []
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for near in ((y+i, x+j) for i in (-1, 0, 1) for j in (-1, 0, 1)):
                if near in todo:
                    todo.remove(near)
                    stack.append(near)
        yield np.array(pixels).T


def _smooth_fill(img, mask):
    """Lan màu từ mép vào trong; không tạo vệt tỏa như khi ngoại suy gradient."""
    out = img.astype(np.float32)
    ys, xs = np.nonzero(mask)
    window = np.s_[max(0, ys.min()-2):ys.max()+3, max(0, xs.min()-2):xs.max()+3]
    area, hole = out[window], mask[window]
    area[hole] = np.median(area[~hole], axis=0)
    for _ in range(300):
        p = np.pad(area, ((1, 1), (1, 1), (0, 0)), mode="edge")
        area[hole] = ((p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4)[hole]
    # Thêm lại hạt ảnh để chỗ vá không quá nhẵn so với xung quanh.
    grain = np.random.default_rng(0).normal(0, 3, int(hole.sum()))
    area[hole] += grain[:, None]
    return np.rint(out).clip(0, 255).astype(np.uint8)


def _ring_spread(values, mask):
    """Độ chênh sáng quanh một vùng; lớn nghĩa là vùng đó nằm trên viền của vật thể."""
    ys, xs = np.nonzero(mask)
    window = np.s_[max(0, ys.min()-12):ys.max()+13, max(0, xs.min()-12):xs.max()+13]
    part = mask[window]
    ring = archive_extreme(part, 11, True) & ~archive_extreme(part, 5, True)
    return np.subtract(*np.percentile(values[window][ring], [75, 25])) if ring.any() else 255


def auto_damage_mask(img, params):
    """Chỉ chọn hai kiểu hư hỏng chắc chắn: vệt xước dài mảnh và đốm trắng trên nền mịn."""
    gray = archive_gray(img)
    mask = np.zeros(gray.shape, bool)

    # 1. Vệt xước: phải dài và mảnh, để hạt nhiễu trên nền loang không bị lấp.
    dark = params["mode"].startswith("Black")
    lines = _scratch_response(gray, params["tk"], dark) > params["t"]
    for ys, xs in _blobs(lines):
        length = max(np.ptp(ys), np.ptp(xs)) + 1
        if length >= max(30, min(gray.shape) // 12) and len(ys) / length <= 7:
            along = ys if np.ptp(ys) >= np.ptp(xs) else xs
            for start in range(along.min(), along.max() + 1, 30):  # Xét từng đoạn ngắn.
                part = (along >= start) & (along < start + 30)
                if not part.any():
                    continue
                piece = np.zeros_like(mask)
                piece[ys[part], xs[part]] = True
                if _ring_spread(gray, piece) < 30:  # Bỏ viền cằm, chân tóc, mép áo.
                    mask |= archive_extreme(piece, 3, True)

    # 2. Đốm tróc sáng: sáng hơn hẳn xung quanh, gọn, và nằm trên vùng mịn (da mặt, áo).
    size = max(15, min(51, min(gray.shape) // 12)) | 1
    spots = _scratch_response(gray, size, False) > 42
    spots = archive_extreme(archive_extreme(spots, 3, False), 3, True)
    values = gray.astype(np.float32)
    texture = np.abs(values - local_mean(values, 2))
    for ys, xs in _blobs(spots):
        area = len(ys)
        box = (np.ptp(ys) + 1) * (np.ptp(xs) + 1)
        if not (60 <= area <= 0.012 * gray.size and area / box >= 0.35):
            continue
        y0, x0 = max(0, ys.min() - 12), max(0, xs.min() - 12)
        window = np.s_[y0:ys.max() + 13, x0:xs.max() + 13]
        blob = np.zeros(gray[window].shape, bool)
        blob[ys - y0, xs - x0] = True
        ring = archive_extreme(blob, 19, True) & ~archive_extreme(blob, 7, True)
        if (ring.any() and np.median(texture[window][ring]) < 5.5
                and np.median(values[ys, xs]) - np.median(values[window][ring]) > 30
                and np.subtract(*np.percentile(values[window][ring], [75, 25])) < 50
                and np.median(values[window][ring]) > 90):
            mask[window] |= archive_extreme(blob, 9, True)
    return mask


def auto_restore_archive(app):
    """Tự chọn tham số, xóa vết xước, khử nhiễu và tăng cường, luôn bắt đầu từ ảnh gốc."""
    app.auto_job = None
    if app.original is None:
        return
    start = time.time()

    def report(text):
        app.status.set(text)
        app.root.update_idletasks()

    app.root.config(cursor="watch")
    try:
        if not np.array_equal(app.current, app.original):
            app.commit(app.original.copy(), "Bắt đầu lại từ ảnh gốc.")
        app.clear_mask()

        report("Tự động 1/3: phân tích ảnh và tìm vết xước...")
        params = auto_params_archive(app.current)
        app.mode.set(params["mode"])
        app.otsu.set(params["otsu"])
        app.bright.set(params["bright"])
        app.select.set(params["select"])
        app.method.set(params["method"])
        _set_archive_params(app, params, ("t", "tk", "tol", "k", "open", "close", "dilate", "radius"))
        _cancel_slider_jobs(app)

        mask = auto_damage_mask(app.current, params)
        ratio = float(mask.mean())
        if 0 < ratio <= MAX_SCRATCH_RATIO:
            report(f"Tự động 2/3: lấp vùng hư hỏng ({ratio:.1%} ảnh)...")
            app.commit(_smooth_fill(app.current, mask), "Đã lấp vùng hư hỏng.")
            note = f"đã lấp {ratio:.1%} ảnh"
        else:
            note = "không thấy hư hỏng rõ ràng" if ratio == 0 else "bỏ qua lấp vì mặt nạ quá rộng"

        # Ước lượng lại trên ảnh đã lấp xước để vết xước không làm sai mức nhiễu.
        report("Tự động 3/3: khử nhiễu và tăng cường (ảnh lớn sẽ lâu)...")
        params = auto_params_archive(app.current)
        # Không chỉnh tương phản: ảnh cũ dễ bị đậm và gắt.
        params["clip"], params["gamma"] = 0, 100  # Giữ nguyên tông màu ảnh gốc.
        _set_archive_params(app, params, ("median", "h", "clip", "gamma", "alpha"))
        _cancel_slider_jobs(app)
        app.make_preview()
        app.apply_preview()
        app.status.set(
            f"Tự phục chế xong ({time.time() - start:.1f}s): {note} | median={params['median']}, "
            f"h={params['h']}, clip={params['clip'] / 10:.1f}, gamma={params['gamma'] / 100:.2f}, "
            f"alpha={params['alpha'] / 10:.1f}"
        )
    except (ValueError, MemoryError) as error:
        messagebox.showerror("Lỗi tự phục chế", str(error))
    finally:
        app.root.config(cursor="")


def run_archive_auto():
    root = tk.Tk()
    app = ArchiveApp(root)
    top = root.winfo_children()[0]
    ttk.Button(top, text="Tự phục chế", command=lambda: auto_restore_archive(app)).pack(side="left", padx=2, pady=2)
    ttk.Button(top, text="Tối ưu (GT)", command=lambda: apply_auto_params_archive_gt(app)).pack(side="left", padx=2, pady=2)
    default = Path(__file__).with_name("anh_cu.png")
    if default.is_file():
        app.load(str(default))
    root.mainloop()
# endregion

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Xóa vật thể và phục chế ảnh cũ")
    parser.add_argument("--anh-cu", action="store_true", help="Mở giao diện phục chế ảnh cũ")
    if parser.parse_args().anh_cu:
        run_archive_auto()
    else:
        run_object_removal()
