"""Xử lý ảnh RGB uint8. Các mặt nạ là ma trận bool cùng kích thước ảnh."""

from dataclasses import dataclass

import cv2
import numpy as np

from chapters_2_3 import can_bang_histogram, gaussian, ghep_sang, phan_tich, tach_sang, u8
from chapters_6_7 import NEIGHBORS


DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))


@dataclass(frozen=True)
class Settings:
    dot_threshold: int = 48
    scratch_threshold: int = 32
    gamma: float = 1.0
    histogram: float = 0.0
    sharpen: float = 0.0


def grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def clean_dots(image, threshold, protected):
    """Trung vị 3×3 có chọn lọc, tránh thay các điểm thuộc đường mảnh."""
    gray = grayscale(image)
    mask = np.zeros(gray.shape, dtype=bool)
    if threshold <= 0 or min(gray.shape) < 3:
        return image.copy(), mask
    median = cv2.medianBlur(image, 3)
    center = gray.astype(np.int16)
    h, w = gray.shape
    padded = np.pad(center, 1, mode="edge")
    similar = np.zeros(gray.shape, dtype=np.uint8)
    for dy, dx in NEIGHBORS:
        neighbor = padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        similar += np.abs(neighbor - center) <= max(6, threshold // 3)
    mask = (cv2.absdiff(gray, grayscale(median)) >= threshold) & (similar <= 1)
    mask &= ~protected
    mask[[0, -1], :] = False
    mask[:, [0, -1]] = False
    clean = image.copy()
    clean[mask] = median[mask]
    return clean, mask


def line_kernel(dx, dy, radius):
    kernel = np.zeros((2 * radius + 1, 2 * radius + 1), np.uint8)
    offsets = np.arange(-radius, radius + 1)
    kernel[radius + dy * offsets, radius + dx * offsets] = 1
    return kernel


def find_scratches(image, threshold, protected):
    """Top-Hat/Black-Hat, Otsu và hình thái theo bốn hướng."""
    gray = grayscale(image)
    h, w = gray.shape
    directions = np.zeros((len(DIRECTIONS), h, w), dtype=bool)
    if min(h, w) < 11:
        return directions
    values, gap = gray.astype(np.int16), 4
    padded = np.pad(values, gap, mode="edge")
    length = max(5, min(18, round(min(h, w) / 75)))
    for index, (dx, dy) in enumerate(DIRECTIONS):
        cross = line_kernel(-dy, dx, 3)
        along = line_kernel(dx, dy, length)
        link = line_kernel(dx, dy, 1)
        sx, sy = -dy * gap, dx * gap
        left = padded[gap - sy:gap - sy + h, gap - sx:gap - sx + w]
        right = padded[gap + sy:gap + sy + h, gap + sx:gap + sx + w]
        for operation, flank in (
            (cv2.MORPH_TOPHAT, values - np.maximum(left, right)),
            (cv2.MORPH_BLACKHAT, np.minimum(left, right) - values),
        ):
            response = cv2.morphologyEx(gray, operation, cross, borderType=cv2.BORDER_REPLICATE)
            otsu, _ = cv2.threshold(response, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            high = max(threshold, min(int(otsu), threshold * 3 // 2))
            low = max(10, high // 2)
            weak = (response >= low) & (flank >= low) & ~protected
            weak &= np.abs(left - right) <= np.maximum(16, flank)
            strong = weak & (response >= high) & (flank >= high)
            joined = cv2.morphologyEx(weak.astype(np.uint8), cv2.MORPH_CLOSE, link)
            aligned = cv2.morphologyEx(joined, cv2.MORPH_OPEN, along).astype(bool)
            seeds = cv2.dilate((aligned & strong).astype(np.uint8), along).astype(bool)
            support = cv2.dilate((aligned & seeds).astype(np.uint8), line_kernel(-dy, dx, 1))
            directions[index] |= weak & (support > 0)
    return directions


def grow_region(image, seed, radius, tolerance=22):
    """Region Growing bốn lân cận, chặn trong vùng quanh điểm bấm."""
    x, y = seed
    h, w = image.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("Điểm chọn nằm ngoài ảnh.")
    x0, y0 = max(0, x - radius), max(0, y - radius)
    x1, y1 = min(w, x + radius + 1), min(h, y + radius + 1)
    crop = grayscale(image[y0:y1, x0:x1])
    yy, xx = np.ogrid[y0:y1, x0:x1]
    blocked = (xx - x) ** 2 + (yy - y) ** 2 > radius ** 2
    mask = np.pad(blocked.astype(np.uint8), 1)
    flags = 4 | (2 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    cv2.floodFill(crop, mask, (x - x0, y - y0), 0, tolerance, tolerance, flags)
    result = np.zeros((h, w), dtype=bool)
    result[y0:y1, x0:x1] = mask[1:-1, 1:-1] == 2
    return result


def refine_spots(image, selected, polarity, threshold=24):
    """Thu hẹp vùng tô vào mảng sáng hoặc tối nổi bật trong chính vùng đó."""
    if polarity not in ("bright", "dark"):
        raise ValueError("Chọn lọc mảng sáng hoặc tối.")
    x0, y0, x1, y1 = patch_bounds(selected, margin=23)
    gray = cv2.GaussianBlur(grayscale(image[y0:y1, x0:x1]), (3, 3), 0.65)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    mode = cv2.MORPH_TOPHAT if polarity == "bright" else cv2.MORPH_BLACKHAT
    response = cv2.morphologyEx(gray, mode, kernel, borderType=cv2.BORDER_REPLICATE)
    selected_crop = selected[y0:y1, x0:x1]
    strong = (response >= threshold) & selected_crop
    nearby = cv2.dilate(strong.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    refined = nearby & selected_crop & (response >= threshold // 2)
    result = np.zeros_like(selected)
    result[y0:y1, x0:x1] = refined
    return result


def scan_wear(image, selected, protected, polarity="bright", threshold=27, sample=None, thin_only=False):
    """Tách mảng bong và vết nứt trong vùng tìm kiếm, có thể kèm mẫu màu Lab."""
    if polarity not in ("bright", "dark"):
        raise ValueError("Chọn quét vết sáng hoặc vết tối.")
    allowed = selected & ~protected
    x0, y0, x1, y1 = patch_bounds(allowed, margin=25)
    box = np.s_[y0:y1, x0:x1]
    rgb = image[box]
    raw = grayscale(rgb)
    gray = cv2.GaussianBlur(raw, (3, 3), 0.52)
    sign = 1 if polarity == "bright" else -1
    op = cv2.MORPH_TOPHAT if sign > 0 else cv2.MORPH_BLACKHAT
    radius = max(11, min(24, round(min(image.shape[:2]) / 35)))
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    thin = cv2.morphologyEx(gray, op, small, borderType=cv2.BORDER_REPLICATE)
    thick = cv2.morphologyEx(gray, op, large, borderType=cv2.BORDER_REPLICATE)
    center = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), max(2.0, radius / 4))
    residual = sign * (gray - center)
    edge = cv2.morphologyEx(raw, op, small, borderType=cv2.BORDER_REPLICATE)
    cutoff = max(10, int(threshold))

    weak = ((thin >= cutoff * 0.46) & (edge >= cutoff * 0.53) & (residual >= cutoff * 0.12))
    weak |= (thick >= cutoff * 0.60) & (residual >= cutoff * 0.20)
    strong = ((thin >= cutoff * 0.86) & (edge >= cutoff) & (residual >= cutoff * 0.20))
    strong |= (thick >= cutoff) & (residual >= cutoff * 0.34)
    strong |= (edge >= cutoff * 1.45) & (residual >= cutoff * 0.22)
    distance = None
    if sample is not None:
        # Mẫu vết hỏng giúp phân biệt lớp giấy lộ ra với vùng sáng tự nhiên.
        sx, sy = sample
        h, w = image.shape[:2]
        if not (0 <= sx < w and 0 <= sy < h):
            raise ValueError("Mẫu màu phải nằm trong ảnh.")
        patch = image[max(0, sy - 1):sy + 2, max(0, sx - 1):sx + 2]
        sample_lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        # Điểm người dùng bấm có ích với vết mảnh; trung vị giảm ảnh hưởng nhiễu.
        click = cv2.cvtColor(image[sy:sy + 1, sx:sx + 1], cv2.COLOR_RGB2LAB)[0, 0]
        reference = 0.72 * click + 0.28 * np.median(sample_lab, axis=0)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        offset = (lab - reference) * np.array([0.48, 1.0, 1.0], dtype=np.float32)
        distance = np.sqrt(np.sum(offset**2, axis=2))
        weak &= distance <= 27
        strong &= distance <= 23
        strong |= (distance <= 13) & (thick >= cutoff * 0.7) & (residual >= cutoff * 0.18)

    if thin_only:
        # Một đường nứt mảnh khác nền ở cả hai phía. Quét nhiều góc để
        # những đoạn chéo và đứt quãng ngắn vẫn có thể nối thành vệt.
        height, width = gray.shape
        response = (edge >= cutoff * 0.72) & (residual >= cutoff * 0.12) & allowed[box]
        if distance is not None:
            response &= distance <= 29
        padded = np.pad(raw.astype(np.float32), 4, mode="edge")
        fine = np.zeros_like(gray, dtype=bool)
        for angle in range(0, 180, 15):
            rad = np.deg2rad(angle)
            dx, dy = np.cos(rad), np.sin(rad)
            sx, sy = round(-3 * dy), round(3 * dx)
            left = padded[4 - sy:4 - sy + height, 4 - sx:4 - sx + width]
            right = padded[4 + sy:4 + sy + height, 4 + sx:4 + sx + width]
            across = np.minimum(sign * (raw - left), sign * (raw - right))
            candidate = response & (across >= cutoff * 0.40)
            along = np.zeros((9, 9), np.uint8)
            ex, ey = round(4 * dx), round(4 * dy)
            cv2.line(along, (4 - ex, 4 - ey), (4 + ex, 4 + ey), 1, 1)
            bridge = np.zeros((3, 3), np.uint8)
            ex, ey = round(dx), round(dy)
            cv2.line(bridge, (1 - ex, 1 - ey), (1 + ex, 1 + ey), 1, 1)
            joined = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_CLOSE, bridge)
            line = cv2.morphologyEx(joined, cv2.MORPH_OPEN, along)
            vicinity = cv2.dilate(line, np.ones((3, 3), np.uint8)).astype(bool)
            fine |= vicinity & response & (across >= cutoff * 0.29)
        result = np.zeros_like(selected, dtype=bool)
        result[box] = fine
        return result

    weak &= allowed[box]
    strong &= weak
    # Ngưỡng kép: hạt giống mạnh giữ lại các đoạn yếu thực sự nối với vết.
    link = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    linked = cv2.morphologyEx(weak.astype(np.uint8), cv2.MORPH_CLOSE, link).astype(bool) & allowed[box]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(linked.astype(np.uint8), connectivity=8)
    seeds = np.bincount(labels[strong], minlength=count)
    area = stats[:, cv2.CC_STAT_AREA]
    accepted = (area >= 3) & (seeds >= np.maximum(1, np.ceil(area * 0.055)))
    accepted[0] = False
    mask = accepted[labels]
    # Chỉ nới mép một pixel khi đáp ứng ở ảnh gốc còn đủ mạnh.
    rim = cv2.dilate(mask.astype(np.uint8), link).astype(bool)
    still_damaged = (edge >= cutoff * 0.45) & (residual >= cutoff * 0.08)
    if sample is not None:
        still_damaged &= distance <= 29
    mask |= rim & still_damaged & allowed[box]
    result = np.zeros_like(selected, dtype=bool)
    result[box] = mask
    return result


def find_flakes(image, excluded):
    """Tìm mảng bong nhỏ dựa trên độ nổi, độ bão hòa và nền ở quanh mảng."""
    h, w = image.shape[:2]
    found = np.zeros((h, w), dtype=bool)
    side = min(h, w)
    if side < 21:
        return found
    step = max(1, min(3, round(side / 470)))
    raw_light = grayscale(image)
    light = cv2.GaussianBlur(raw_light, (3, 3), 0.65)
    chroma = np.ptp(image.astype(np.float32), axis=2)
    roi_chroma = cv2.GaussianBlur(chroma, (0, 0), 4.0 * step)
    chroma_drop = roi_chroma - chroma
    colored = np.percentile(chroma, 60) >= 12
    center = cv2.GaussianBlur(light.astype(np.float32), (0, 0), 4.0 * step)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20 * step + 1, 20 * step + 1))
    join = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    candidates = []
    for mode, sign in ((cv2.MORPH_TOPHAT, 1), (cv2.MORPH_BLACKHAT, -1)):
        if sign < 0 and colored:
            continue
        contrast = cv2.morphologyEx(light, mode, kernel, borderType=cv2.BORDER_REPLICATE)
        local = sign * (light - center)
        # Khi độ sáng chỉ nhô nhẹ, cần thêm dấu hiệu lớp màu bị mất.
        faded = (chroma_drop >= 4) & (roi_chroma >= 13)
        strong = ((contrast >= 25) & (local >= 19)) | ((contrast >= 18) & (local >= 5) & faded)
        weak = ((contrast >= 13) & (local >= 5)) | ((contrast >= 11) & (local >= 1) & faded)
        if sign < 0:
            # Hạn chế nhầm mắt, tóc, chữ và bóng đổ với lớp màu bong tối.
            strong &= (local >= 26) & ((roi_chroma < 9) | faded)
            weak &= (local >= 8) & ((roi_chroma < 9) | faded)
        weak &= ~excluded
        strong &= weak
        closed = cv2.morphologyEx(weak.astype(np.uint8), cv2.MORPH_CLOSE, join)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        for label in range(1, count):
            x, y, width, height, area = map(int, stats[label])
            if (area < 9 * step or area > 720 * step**2 or min(width, height) < 3
                    or max(width, height) > 44 * step or max(width, height) > 3.8 * min(width, height)
                    or area < 0.16 * width * height
                    or x < 3 or y < 3 or x + width > w - 3 or y + height > h - 3):
                continue
            x0, y0 = max(0, x - 5 * step), max(0, y - 5 * step)
            x1, y1 = min(w, x + width + 5 * step), min(h, y + height + 5 * step)
            box = np.s_[y0:y1, x0:x1]
            component = (labels[box] == label) & ~excluded[box]
            seeds = component & strong[box]
            if seeds.sum() < max(5, area * 0.18):
                continue
            around = cv2.dilate(component.astype(np.uint8), np.ones((4 * step + 1, 4 * step + 1), np.uint8)) > 0
            ring = around & ~(component | excluded[box] | weak[box])
            if ring.sum() < max(12, min(90, area // 2)):
                continue
            value = np.median(light[box][seeds])
            boundary = sign * (value - light[box][ring].astype(np.float32))
            loss = float(np.median(chroma_drop[box][seeds]))
            separation = float(np.median(boundary))
            agreement = float((boundary >= 8).mean())
            if colored and loss < 2.5 and (loss < -3 or separation < 63):
                continue
            if separation < (12 if sign > 0 and loss >= 4 else 21) or agreement < 0.72:
                continue
            support = component & (weak[box] | (contrast[box] >= 13))
            # Thu lại viền mảng đã làm mờ ở bước dò. Chỉ nới về phía còn lệch
            # rõ so với nền sạch, không giãn cả mặt nạ sang chi tiết lân cận.
            rim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * step + 1, 4 * step + 1))
            rim = cv2.dilate(support.astype(np.uint8), rim_kernel) > 0
            closed_support = cv2.morphologyEx(support.astype(np.uint8), cv2.MORPH_CLOSE, join).astype(bool)
            outside = np.pad((~closed_support).astype(np.uint8), 1, constant_values=1)
            cv2.floodFill(outside, None, (0, 0), 2)
            inside = outside[1:-1, 1:-1] == 1
            relative = sign * (raw_light[box] - float(np.median(raw_light[box][ring])))
            plausible = relative >= max(10.0, separation * 0.44)
            if colored and loss >= 4:
                plausible &= chroma[box] <= np.median(chroma[box][ring]) + 2
            support |= (rim | inside) & plausible & ~excluded[box]
            score = separation + min(46.0, 3.5 * max(0.0, loss)) + 8 * agreement
            candidates.append((score, box, support))

    # Xử lý những mảng rõ nhất. Giữ diện tích sửa tự động nhỏ để tránh làm phẳng ảnh.
    limit = max(24, int(h * w * 0.009))
    used = 0
    for _, box, mask in sorted(candidates, key=lambda candidate: candidate[0], reverse=True)[:18]:
        new = mask & ~found[box]
        added = int(new.sum())
        if used + added <= limit:
            found[box] |= new
            used += added
    return found


def automatic_masks(image, settings, manual, protected):
    """Sinh hai mặt nạ tự động từ chính ảnh, để giao diện có thể chỉnh sửa."""
    excluded = manual | protected
    clean, _ = clean_dots(image, settings.dot_threshold, excluded)
    flakes = find_flakes(clean, excluded)
    directions = find_scratches(clean, max(48, settings.scratch_threshold), excluded | flakes)
    # Ở ảnh màu, giữ vết mảnh chỉ khi hai bên còn màu rõ hơn ở tâm vết.
    # Biên tóc, nếp áo có thể đủ thẳng nhưng thường giữ sắc độ của nền.
    colors = clean.astype(np.float32)
    maximum = colors.max(axis=2)
    chroma = maximum - colors.min(axis=2)
    if np.percentile(chroma, 60) >= 12 and directions.any():
        saturation = 100 * chroma / np.maximum(maximum, 1)
        light = grayscale(clean).astype(np.float32)
        h, w = excluded.shape
        gap = 4
        padded = np.pad(saturation, gap, mode="edge")
        padded_light = np.pad(light, gap, mode="edge")
        for index, (dx, dy) in enumerate(DIRECTIONS):
            sx, sy = -dy * gap, dx * gap
            left = np.s_[gap - sy:gap - sy + h, gap - sx:gap - sx + w]
            right = np.s_[gap + sy:gap + sy + h, gap + sx:gap + sx + w]
            faded = np.minimum(padded[left], padded[right]) - saturation
            brighter = light >= (padded_light[left] + padded_light[right]) / 2
            evidence = (faded >= np.where(brighter, 6, 11)) & directions[index]
            # Chỉ nhận đoạn thẳng đã có bằng chứng màu ở nhiều pixel kề nhau.
            run = cv2.morphologyEx(evidence.astype(np.uint8), cv2.MORPH_CLOSE, line_kernel(dx, dy, 1))
            run = cv2.morphologyEx(run, cv2.MORPH_OPEN, line_kernel(dx, dy, 2))
            directions[index] &= cv2.dilate(run, line_kernel(dx, dy, 2)).astype(bool)
    return directions, flakes


def find_crack_network(image, excluded):
    """Định vị điểm giao của nhiều vết nứt sáng–tối, rồi chỉ sửa quanh các nhánh."""
    height, width = image.shape[:2]
    empty = np.zeros((height, width), dtype=bool)
    if min(height, width) < 120:
        return empty
    scale = min(1.0, 900 / max(height, width))
    w, h = round(width * scale), round(height * scale)
    if min(w, h) < 21:
        return empty
    if scale < 1:
        preview = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        skip = cv2.resize(excluded.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    else:
        preview, skip = image, excluded

    selection = ~skip
    bright = scan_wear(preview, selection, skip, "bright", 12, thin_only=True)
    dark = scan_wear(preview, selection, skip, "dark", 12, thin_only=True)
    # Nếp gấp giấy thường có mép sáng sát bóng tối. Ưu tiên các đoạn có cả hai.
    nearby = np.ones((5, 5), np.uint8)
    paired = (bright & (cv2.dilate(dark.astype(np.uint8), nearby) > 0))
    paired |= dark & (cv2.dilate(bright.astype(np.uint8), nearby) > 0)
    size = min(h, w)
    minimum_length = max(25, round(0.14 * size))
    raw = cv2.HoughLinesP(paired.astype(np.uint8) * 255, 1, np.pi / 180,
                         threshold=max(22, minimum_length // 2), minLineLength=minimum_length, maxLineGap=8)
    if raw is None or raw.size < 32:
        return empty

    lines = raw.reshape(-1, 4)
    lengths = np.linalg.norm(lines[:, 2:] - lines[:, :2], axis=1)
    lines = lines[np.argsort(-lengths, kind="stable")[:100]]
    start, end = lines[:, :2], lines[:, 2:]
    vector = end - start
    angle = (np.degrees(np.arctan2(vector[:, 1], vector[:, 0])) % 180 / 20).astype(int)
    votes = np.zeros((9, h, w), dtype=np.uint8)
    band = max(11, size // 17)
    for p, q, bin_index in zip(start, end, angle, strict=True):
        layer = np.zeros((h, w), dtype=np.uint8)
        cv2.line(layer, tuple(p), tuple(q), 1, band, cv2.LINE_8)
        votes[bin_index] += layer
    counts = votes.sum(axis=0)
    diversity = (votes >= 2).sum(axis=0)
    score = counts * np.minimum(diversity, 5)
    score[(diversity < 3) | (counts < 9)] = 0
    y, x = np.unravel_index(score.argmax(), score.shape)
    if score[y, x] < 33:
        return empty

    # Chọn các nhánh đi qua gần nút giao, thay vì lấy cả khu vực quanh đó.
    point = np.array([x, y])
    projected = np.clip(((point - start) * vector).sum(axis=1) / (vector**2).sum(axis=1), 0, 1)
    distance = np.linalg.norm(start + projected[:, None] * vector - point, axis=1)
    corridor = np.zeros((h, w), dtype=np.uint8)
    tight = np.zeros_like(corridor)
    for p, q in lines[distance <= max(20, 0.115 * size)].reshape(-1, 2, 2):
        cv2.line(corridor, tuple(p), tuple(q), 1, max(9, size // 31), cv2.LINE_8)
        cv2.line(tight, tuple(p), tuple(q), 1, max(5, size // 65), cv2.LINE_8)
    network = (paired & (corridor > 0)) | ((bright | dark) & (tight > 0))
    if scale < 1:
        # Dò lại ở độ phân giải thật: viền hẹp dễ bị nhòe khi thu nhỏ ảnh.
        bounded = cv2.resize(corridor, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
        network = scan_wear(image, bounded, excluded, "bright", 12, thin_only=True)
        network |= scan_wear(image, bounded, excluded, "dark", 12, thin_only=True)
    return network & ~excluded


def automatic_repair_masks(image, settings, manual, protected):
    directions, flakes = automatic_masks(image, settings, manual, protected)
    cracks = find_crack_network(image, manual | protected)
    if cracks.any():
        # Khi có mạng nứt rõ, giữ các đề xuất sửa mảng/vệt quanh mạng nứt.
        # Lọc chấm vẫn xử lý các điểm nhiễu cô lập trên toàn ảnh.
        radius = max(12, min(55, round(0.08 * min(cracks.shape))))
        footprint = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        neighborhood = cv2.dilate(cracks.astype(np.uint8), footprint).astype(bool)
        directions &= neighborhood
        flakes &= neighborhood
    return directions, flakes, cracks


def fill_thin(image, directions, excluded):
    """Nội suy Gaussian theo hướng cắt ngang vết. Chỉ dùng phía còn sạch."""
    mask = directions.any(axis=0)
    if not mask.any():
        return image.copy(), mask
    known = (~(mask | excluded)).astype(np.float32)
    samples = image.astype(np.float32) * known[..., None]
    sums = np.zeros_like(samples)
    hits = np.zeros(mask.shape, dtype=np.uint8)
    steps = np.arange(-7, 8)
    weights = np.exp(-0.5 * (steps / 3.0) ** 2).astype(np.float32)
    for (dx, dy), selected in zip(DIRECTIONS, directions, strict=True):
        if not selected.any():
            continue
        kernel = np.zeros((15, 15), dtype=np.float32)
        kernel[7 + dx * steps, 7 - dy * steps] = weights
        denominator = cv2.filter2D(known, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        numerator = cv2.filter2D(samples, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        valid = selected & (denominator > 0.25)
        sums[valid] += numerator[valid] / denominator[valid, None]
        hits[valid] += 1
    filled = hits > 0
    result = image.copy()
    result[filled] = u8(sums[filled] / hits[filled, None])
    return result, filled


def patch_bounds(mask, margin=5):
    rows, cols = np.where(mask)
    if not rows.size:
        raise ValueError("Hãy khoanh một vùng hỏng trước.")
    h, w = mask.shape
    return (max(0, int(cols.min()) - margin), max(0, int(rows.min()) - margin),
            min(w, int(cols.max()) + margin + 1), min(h, int(rows.max()) + margin + 1))


def lbp_map(gray):
    """Phiên bản NumPy của lbp_code, giữ thứ tự bit và phép so sánh >."""
    h, w = gray.shape
    codes = np.zeros(gray.shape, dtype=np.uint8)
    center = gray[1:-1, 1:-1]
    for bit, (dy, dx) in enumerate(NEIGHBORS):
        neighbor = gray[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        codes[1:-1, 1:-1] |= (neighbor > center).astype(np.uint8) << bit
    return codes


def ring_histogram(gray, ring):
    counts = np.bincount(lbp_map(gray)[ring], minlength=256)
    return counts / max(1, counts.sum())


def suggest_donor(image, mask, unavailable):
    """Tìm mảng sạch tương tự theo màu ở phần chồng lấn và histogram LBP."""
    x0, y0, x1, y1 = patch_bounds(mask)
    width, height = x1 - x0, y1 - y0
    if width < 3 or height < 3 or max(width, height) > 140:
        raise ValueError("Hãy khoanh từng mảng nhỏ để chương trình tìm nguồn phù hợp.")
    target = image[y0:y1, x0:x1]
    local_mask = mask[y0:y1, x0:x1]
    bad = unavailable[y0:y1, x0:x1]
    ring = (cv2.dilate(local_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~bad
    valid_lbp = cv2.erode((~bad).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    texture_ring = ring & valid_lbp
    texture_ring[[0, -1], :] = False
    texture_ring[:, [0, -1]] = False
    if ring.sum() < 10 or texture_ring.sum() < 8:
        raise ValueError("Vùng khoanh có quá ít nền sạch xung quanh.")
    reference = target[ring].astype(np.float32)
    reference_hist = ring_histogram(grayscale(target), texture_ring)
    estimated = cv2.inpaint(target, local_mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    expected_core = cv2.GaussianBlur(estimated, (5, 5), 1.0)[local_mask].astype(np.float32)
    image_h, image_w = mask.shape
    reach = max(55, min(145, 3 * max(width, height)))
    step = max(3, reach // 13)
    distances = []
    for y in range(max(0, y0 - reach), min(image_h - height, y0 + reach) + 1, step):
        for x in range(max(0, x0 - reach), min(image_w - width, x0 + reach) + 1, step):
            if unavailable[y:y + height, x:x + width].any():
                continue
            src = image[y:y + height, x:x + width]
            delta = reference - src[ring]
            offset = np.clip(np.median(delta, axis=0), -24, 24)
            color = abs(delta - offset).mean() + 0.37 * abs(offset).mean()
            distances.append((float(color + 0.008 * (abs(x - x0) + abs(y - y0))), x, y))
    if not distances:
        raise ValueError("Không tìm được mảng nguồn sạch gần vùng đã khoanh.")
    ranked = []
    for color, x, y in sorted(distances)[:32]:
        candidate = image[y:y + height, x:x + width]
        hist = ring_histogram(grayscale(candidate), texture_ring)
        difference = 0.5 * np.sum((reference_hist - hist) ** 2 / (reference_hist + hist + 1e-9))
        offset = np.clip(np.median(reference - candidate[ring], axis=0), -24, 24)
        core = cv2.GaussianBlur(candidate, (5, 5), 1.0)[local_mask].astype(np.float32)
        mismatch = np.abs(core + offset - expected_core).mean()
        ranked.append((color + 14 * difference + 0.65 * mismatch, x, y))
    _, x, y = min(ranked)
    return x + width // 2, y + height // 2


def donor_bounds(mask, donor):
    x0, y0, x1, y1 = patch_bounds(mask)
    width, height = x1 - x0, y1 - y0
    x, y = donor[0] - width // 2, donor[1] - height // 2
    h, w = mask.shape
    if x < 0 or y < 0 or x + width > w or y + height > h:
        raise ValueError("Mảng nguồn nằm sát mép. Hãy chọn tâm xa mép ảnh hơn.")
    return x, y, x + width, y + height


def fill_patch(image, mask, donor, unavailable, baseline=None):
    """Ghép mảng nguồn, cân lệch màu ở mép và chỉ ghi vào mặt nạ đích."""
    x0, y0, x1, y1 = patch_bounds(mask)
    sx, sy, ex, ey = donor_bounds(mask, donor)
    if unavailable[sy:ey, sx:ex].any():
        raise ValueError("Mảng nguồn chồng lên vùng cần sửa. Hãy chọn nguồn sạch khác.")
    target = image[y0:y1, x0:x1]
    source = image[sy:ey, sx:ex].astype(np.float32)
    hole = mask[y0:y1, x0:x1]
    ring = (cv2.dilate(hole.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    ring &= ~unavailable[y0:y1, x0:x1]
    if ring.any():
        source += np.clip(np.median(target[ring] - source[ring], axis=0), -32, 32)
    # Trộn nhẹ với kết quả nội suy ở mép bên trong, để giữ nguyên pixel ngoài mặt nạ.
    inner = cv2.distanceTransform(hole.astype(np.uint8), cv2.DIST_L2, 3)
    alpha = np.clip(inner / 2.5, 0, 1)[..., None]
    smooth = (cv2.inpaint(target, hole.astype(np.uint8), 3, cv2.INPAINT_TELEA)
              if baseline is None else baseline[y0:y1, x0:x1])
    # Giảm trọng số nguồn ở nơi màu nền lệch mạnh để tránh sao chép nét lạ.
    mismatch = cv2.GaussianBlur(np.abs(source - smooth).mean(axis=2), (7, 7), 1.3)
    alpha *= np.clip((42 - mismatch) / 24, 0, 1)[..., None]
    result = image.copy() if baseline is None else baseline.copy()
    result[y0:y1, x0:x1][hole] = u8(alpha * source + (1 - alpha) * smooth)[hole]
    return result


def fill_regions(image, mask, unavailable, baseline=None):
    """Nhóm các vết bong gần nhau. Mỗi nhóm lấy một mảng nguồn riêng."""
    result = (cv2.inpaint(image, mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)
              if baseline is None else baseline.copy())
    groups = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8))
    count, labels = cv2.connectedComponents(groups, connectivity=8)
    area = np.bincount(labels[mask], minlength=count)
    # Chấm nhỏ dùng trực tiếp kết quả nội suy. Ưu tiên tìm nguồn cho mảng lớn.
    for label in np.argsort(-area)[0:24]:
        if label == 0 or area[label] < 15:
            continue
        region = (labels == label) & mask
        try:
            donor = suggest_donor(image, region, unavailable)
            patched = fill_patch(image, region, donor, unavailable, baseline=result)
        except ValueError:
            continue
        result[region] = patched[region]
    return result


def restore(image, settings, manual, protected, directions=None, donor=None, match_patches=False,
            auto_flakes=None, auto_cracks=None):
    """Khử chấm → sửa theo mask → chỉnh tông. Trả ảnh và ba mặt nạ đã áp dụng."""
    shape = image.shape[:2]
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("Cần ảnh RGB 8 bit.")
    if manual.shape != shape or protected.shape != shape:
        raise ValueError("Kích thước mặt nạ phải bằng kích thước ảnh.")
    if settings.gamma <= 0 or not 0 <= settings.histogram <= 1 or settings.sharpen < 0:
        raise ValueError("Gamma phải dương, mức histogram từ 0 đến 1 và làm nét không âm.")
    manual = manual & ~protected
    if auto_flakes is not None and auto_flakes.shape != shape:
        raise ValueError("Kích thước mặt nạ mảng bong không hợp lệ.")
    if auto_cracks is not None and auto_cracks.shape != shape:
        raise ValueError("Kích thước mặt nạ vết nứt không hợp lệ.")
    cracks = np.zeros(shape, dtype=bool) if auto_cracks is None else auto_cracks & ~(manual | protected)
    flakes = np.zeros(shape, dtype=bool) if auto_flakes is None else auto_flakes & ~(manual | protected | cracks)
    regions = manual | flakes | cracks
    if regions.all():
        raise ValueError("Mặt nạ phủ kín ảnh. Hãy chừa nền sạch để lấy mẫu.")
    clean, dots = clean_dots(image, settings.dot_threshold, protected | regions)
    scratches = np.zeros(shape, dtype=bool)
    if directions is not None:
        if directions.shape != (len(DIRECTIONS), *shape):
            raise ValueError("Kích thước mặt nạ vết xước không hợp lệ.")
        clean, scratches = fill_thin(clean, directions & ~(regions | protected), regions)
    if regions.any():
        unavailable = regions | scratches
        baseline = cv2.inpaint(clean, regions.astype(np.uint8), 3, cv2.INPAINT_TELEA)
        if flakes.any():
            baseline = fill_regions(clean, flakes, unavailable, baseline=baseline)
        if manual.any() and donor is not None:
            baseline = fill_patch(clean, manual, donor, unavailable, baseline=baseline)
        elif manual.any() and match_patches:
            baseline = fill_regions(clean, manual, unavailable, baseline=baseline)
        clean = baseline

    if settings.histogram or settings.gamma != 1.0 or settings.sharpen:
        light = tach_sang(clean)
        adjusted = light.copy()
        if settings.histogram:
            adjusted += settings.histogram * (can_bang_histogram(light) - light)
        if settings.gamma != 1.0:
            adjusted = 255 * (np.clip(adjusted, 0, 255) / 255) ** settings.gamma
        if settings.sharpen:
            detail = adjusted - gaussian(adjusted)
            block = cv2.dilate((dots | scratches | regions | protected).astype(np.uint8), np.ones((3, 3), np.uint8))
            detail[(abs(detail) < 2.0) | (block > 0)] = 0
            adjusted += settings.sharpen * detail
        enhanced = ghep_sang(clean, light, adjusted)
        enhanced[protected] = image[protected]
        clean = enhanced
    return clean, dots, scratches | cracks, manual | flakes


def frequency_views(image):
    """DFT tự tính trên ảnh thu nhỏ, trả phổ log, thông thấp, thông cao."""
    h, w = image.shape[:2]
    scale = min(1.0, 144 / max(h, w))
    reduced = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    spectrum, low, high = phan_tich(tach_sang(reduced), d0=max(2, min(reduced.shape[:2]) / 7))
    maximum = spectrum.max()
    if maximum:
        spectrum = spectrum * (255 / maximum)
    return u8(spectrum), u8(low), u8(high + 128)
