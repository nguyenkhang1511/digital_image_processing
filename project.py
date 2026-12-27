"""Phân đoạn, tách nhãn và khôi phục nền cho Xưởng Ảnh."""
import numpy as np

USE_MEDIAN = False

def read_image(path):  # Đọc ảnh và chuẩn hóa về [0, 1].
    from matplotlib.image import imread
    image = imread(path)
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

def brush_stroke(edits, start, end, radius, value):  # Tô số nhãn hoặc ghi -1 để tẩy.
    steps = max(abs(a-b) for a, b in zip(start, end)) + 1
    yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
    disk = yy**2 + xx**2 <= radius**2  # Tính đầu cọ một lần cho cả nét.
    for y, x in np.rint(np.linspace(start, end, steps)).astype(int):
        patch = edits[max(0,y-radius):y+radius+1, max(0,x-radius):x+radius+1]
        dy, dx = max(0, radius-y), max(0, radius-x)
        patch[disk[dy:dy+patch.shape[0], dx:dx+patch.shape[1]]] = value


class Selection:
    """Trạng thái mask ở kích thước ảnh gốc. Các điểm dùng thứ tự (hàng, cột)."""

    def __init__(self, rgb):
        self.image = rgb.astype(np.float32) / 255
        self.levels = pixel_levels(self.image, USE_MEDIAN)
        self.model = None
        self.expansion = 128
        self.grown, self.edits = np.zeros((2, *rgb.shape[:2]), np.int32)
        self.clear()

    def prepare(self):
        if self.model is None:
            self.model = subject_map(self.levels)
            _, score, t = self.model
            self.expansion = 128 + round(0.45*t) if np.median(score) < 0.2*t else 128

    def clear(self):
        self.seeds, self.background, self.markers = [], [], []
        self.active, self.automatic, self.base_mask = 1, True, None
        self.grown.fill(0)
        self.edits.fill(0)

    def masks(self):
        labels = np.where(self.edits, self.edits, self.grown)
        selected = labels == self.active
        keep = (labels > 0) & ~selected
        return selected, keep

    def regrow(self, value=None):
        if self.automatic and self.seeds:
            self.prepare()
            if value is not None:
                points = self.seeds + self.markers
                self.base_mask = subject_mask(self.levels, self.model, points, value)
            self.grown[:] = split_labels(self.base_mask, self.model[0], self.seeds, self.markers, self.background)
        else:
            self.grown.fill(0)
            for point in self.seeds:
                self.grown |= region_growing(self.levels, point, value)

    def switch(self, automatic, value):
        if self.automatic == automatic: return
        self.automatic, self.active = automatic, 1
        self.markers.clear()
        self.background.clear()
        self.edits[self.edits > 1] = 1
        self.regrow(value)

    def select(self, point, action, value):
        if action == "add":
            if point in self.background: self.background.remove(point)
            if point not in self.seeds + self.markers: self.seeds.append(point)
        elif self.automatic and action in ("exclude", "split"):
            if not self.seeds: raise ValueError("Chọn chủ thể trước khi đặt điểm phụ.")
            if action == "split" and not self.grown[point]:
                raise ValueError("Ctrl + bấm vào vật khác trong vùng đã chọn.")
            if point in self.seeds + self.markers + self.background: return
            (self.background if action == "exclude" else self.markers).append(point)
            return self.regrow()
        elif self.markers and (label := self.edits[point] or self.grown[point]) > 0:
            self.active = int(label)
            return
        else:
            self.active, self.seeds = 1, [point]
            self.background.clear()
            self.markers.clear()
            self.edits.fill(0)
        self.regrow(value)

    def paint(self, start, end, radius, tool):
        brush_stroke(self.edits, start, end, radius, self.active if tool == "paint" else -1)


class Repair:
    """Ghép tự động, sau đó vá lại từng phần trong vùng đã xóa."""

    def __init__(self, selection):
        self.mask, self.keep = selection.masks()
        if not self.mask.any() or (self.mask | self.keep).all():
            raise ValueError("Hãy chọn vật thể và chừa lại một vùng nền sạch.")
        self.original = selection.image
        self.image, self.area = restore_background(self.original, self.mask, self.keep)
        self.history = []

    def fill(self, target, source):
        protected, _ = protect_neighbors(self.original, self.mask, self.keep)
        updated, changed = fill_part(self.image, self.area, target, source, keep=protected)
        self.history.append((changed, self.image[changed]))
        self.image = updated

    def undo(self):
        if self.history:
            changed, previous = self.history.pop()
            self.image[changed] = previous
