"""LBP/LBPH và SVM tuyến tính từ chap6,7.py của nhóm."""

NEIGHBORS = (
    (-1, -1), (-1, 0), (-1, 1), (0, 1),
    (1, 1), (1, 0), (1, -1), (0, -1),
)
NORMAL = -1
SCRATCH = 1
LABEL_NAMES = {NORMAL: "Bình thường", SCRATCH: "Có vết xước"}


def lbp_code(image, row, col):
    """Tính mã LBP cho một điểm có đủ 8 lân cận trong ảnh xám."""
    center = image[row][col]
    code = 0
    for bit, (dy, dx) in enumerate(NEIGHBORS):
        neighbor = image[row + dy][col + dx]
        if neighbor > center:
            code += 2 ** bit
    return code


def lbph(image):
    """Tạo histogram 256 phần tử của một vùng ảnh, chuẩn hóa tổng bằng 1."""
    height = len(image)
    width = len(image[0]) if height else 0
    if height < 3 or width < 3 or any(len(row) != width for row in image):
        raise ValueError("Vùng ảnh phải là ma trận chữ nhật, ít nhất 3×3.")

    counts = [0] * 256
    # Bỏ viền một điểm ảnh vì các điểm ở viền thiếu lân cận.
    for row in range(1, height - 1):
        for col in range(1, width - 1):
            counts[lbp_code(image, row, col)] += 1

    total = (height - 2) * (width - 2)
    return [count / total for count in counts]


def linear_score(features, weights, bias):
    """Tính wᵀx − b theo quy ước dấu của slide Chương 7."""
    return sum(w * x for w, x in zip(weights, features, strict=True)) - bias


def train_linear_svm(features, labels, epochs=400, regularization=0.001):
    """Tìm w và b cho SVM biên mềm bằng phương pháp dưới gradient theo lô.

    Trên vector x đã đổi gốc và thang đo, hàm mục tiêu là
    (regularization / 2) * ||w||² + trung bình max(0, 1 - y * (wᵀx - b)).
    Trả về w và b dùng trực tiếp với vector LBPH ban đầu.
    """
    sample_count = len(features)
    if sample_count != len(labels) or set(labels) != {NORMAL, SCRATCH}:
        raise ValueError("Cần một nhãn cho mỗi mẫu và phải có cả hai lớp.")
    dimension = len(features[0])
    if dimension == 0 or any(len(vector) != dimension for vector in features):
        raise ValueError("Các vector đặc trưng phải cùng độ dài và khác rỗng.")
    if epochs <= 0 or regularization <= 0:
        raise ValueError("Số vòng lặp và hệ số điều chuẩn phải dương.")

    # Đổi gốc và thang đo để các tần suất nhỏ dễ dùng khi tối ưu.
    mean = [sum(column) / sample_count for column in zip(*features, strict=True)]
    scale = 10.0
    training_vectors = [
        [scale * (value - average) for value, average in zip(vector, mean, strict=True)]
        for vector in features
    ]
    weights = [0.0] * dimension
    bias = 0.0

    for epoch in range(epochs):
        # Đạo hàm phần điều chuẩn theo w là lambda * w. Không điều chuẩn b.
        gradient_w = [regularization * w for w in weights]
        gradient_b = 0.0

        for vector, label in zip(training_vectors, labels, strict=True):
            margin = label * linear_score(vector, weights, bias)
            if margin < 1.0:
                # Mẫu vi phạm biên đóng góp −y*x cho w và +y cho b.
                scaled_label = label / sample_count
                for j, value in enumerate(vector):
                    gradient_w[j] -= scaled_label * value
                gradient_b += scaled_label

        # Cập nhật sau khi đã cộng đóng góp của tất cả mẫu trong vòng lặp.
        step = 1.0 / (1.0 + epoch / 100.0)
        for j in range(dimension):
            weights[j] -= step * gradient_w[j]
        bias -= step * gradient_b

    # wᵀ[scale * (x − mean)] − b = (scale * w)ᵀx − (b + (scale * w)ᵀmean).
    original_weights = [scale * w for w in weights]
    original_bias = bias + linear_score(mean, original_weights, 0.0)
    return original_weights, original_bias


def predict(features, weights, bias):
    """Đổi dấu của điểm SVM thành nhãn, đồng thời trả điểm để minh họa."""
    score = linear_score(features, weights, bias)
    label = SCRATCH if score > 0.0 else NORMAL
    return label, score
