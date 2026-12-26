"""Demo Chương 6–7: phân loại vùng ảnh xám đã cắt bằng LBPH và SVM.

Chạy mẫu có sẵn: python demo_lbph_svm.py
Thử vùng ảnh PGM dạng văn bản (P2): python demo_lbph_svm.py vung_anh.pgm
Chỉ dùng thư viện chuẩn Python. Các phép tính LBPH và SVM nằm trong file này.
"""

import argparse
import random
from pathlib import Path


# Trọng số đi theo chiều kim đồng hồ, từ góc trên trái (slide 55).
#    1   2   4
#  128   *   8
#   64  32  16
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


def make_demo_samples(pairs, seed):
    """Tạo các cặp vùng 17×17 có cùng nền, một vùng được thêm vết xước."""
    rng = random.Random(seed)
    size = 17
    images, labels = [], []

    for index in range(pairs):
        base = rng.randint(65, 185)
        # Nền phẳng hoặc độ sáng thay đổi đều theo hai trục.
        slope_x = rng.randint(-2, 2)
        slope_y = rng.randint(-2, 2)
        clean = [
            [
                base + slope_x * (col - 8) + slope_y * (row - 8)
                for col in range(size)
            ]
            for row in range(size)
        ]
        scratched = [row[:] for row in clean]
        position = rng.randint(5, 11)
        contrast = rng.choice((-1, 1)) * rng.randint(30, 60)

        # Tạo lần lượt vết dọc, ngang và chéo, có thể sáng hoặc tối.
        for t in range(rng.randint(1, 3), size - rng.randint(1, 3)):
            if index % 3 == 0:
                row, col = t, position
            elif index % 3 == 1:
                row, col = position, t
            else:
                row, col = t, t + (position - 8)
                if not 1 <= col < size - 1:
                    continue
            value = scratched[row][col] + contrast
            scratched[row][col] = max(0, min(255, value))

        images.extend((clean, scratched))
        labels.extend((NORMAL, SCRATCH))

    return images, labels


def read_pgm(path):
    """Đọc PGM văn bản (P2) thành ma trận mức xám, kể cả file có chú thích."""
    lines = Path(path).read_text(encoding="ascii").splitlines()
    tokens = [token for line in lines for token in line.split("#", 1)[0].split()]
    if len(tokens) < 4 or tokens[0] != "P2":
        raise ValueError("Cần ảnh PGM văn bản có dòng đầu là P2.")

    width, height, max_value = map(int, tokens[1:4])
    if width < 3 or height < 3 or not 1 <= max_value <= 65535:
        raise ValueError("Ảnh PGM phải ít nhất 3×3 và mức xám tối đa hợp lệ.")
    pixels = list(map(int, tokens[4:]))
    if len(pixels) != width * height or any(not 0 <= p <= max_value for p in pixels):
        raise ValueError("Số điểm ảnh hoặc giá trị mức xám trong PGM không hợp lệ.")

    return [pixels[start:start + width] for start in range(0, len(pixels), width)]


def main():
    """Chạy ví dụ LBP, huấn luyện SVM, kiểm tra và đọc ảnh P2 nếu được truyền."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", help="Vùng ảnh xám đã cắt, dạng PGM P2")
    args = parser.parse_args()
    input_image = None
    if args.image:
        try:
            input_image = read_pgm(args.image)
        except (OSError, ValueError) as error:
            parser.error(str(error))

    example = [[3, 7, 2], [8, 4, 1], [2, 3, 5]]
    code = lbp_code(example, 1, 1)
    histogram = lbph(example)
    print(f"Ví dụ slide 55: LBP = {code}, histogram[{code}] = {histogram[code]:.1f}")

    train_images, train_labels = make_demo_samples(pairs=80, seed=7)
    test_images, test_labels = make_demo_samples(pairs=24, seed=31)
    train_vectors = [lbph(image) for image in train_images]
    weights, bias = train_linear_svm(train_vectors, train_labels)

    print(f"\nHuấn luyện trên {len(train_images)} vùng ảnh mô phỏng.")
    print("Một số dự đoán trên tập kiểm tra mô phỏng:")
    correct = 0
    for index, (image, expected) in enumerate(zip(test_images, test_labels, strict=True)):
        label, score = predict(lbph(image), weights, bias)
        correct += label == expected
        if index < 8:
            status = "đúng" if label == expected else "sai"
            print(
                f"  Mẫu {index + 1:2}: thật = {LABEL_NAMES[expected]:11} | "
                f"đoán = {LABEL_NAMES[label]:11} | f(x) = {score:+.3f} | {status}"
            )

    total = len(test_images)
    print(f"Đúng {correct}/{total} vùng kiểm tra ({correct / total:.1%}).")

    if input_image is not None:
        label, score = predict(lbph(input_image), weights, bias)
        print(f"\nẢnh bạn cung cấp: {LABEL_NAMES[label]} (f(x) = {score:+.3f}).")
        print("Mô hình demo được huấn luyện bằng ảnh mô phỏng.")


if __name__ == "__main__":
    main()
