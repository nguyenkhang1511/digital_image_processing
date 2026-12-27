"""Các phép toán từ chuong_2_3.py của nhóm."""
import numpy as np


def u8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def tach_sang(anh):
    if anh.dtype != np.uint8 or not anh.size:
        raise ValueError("Cần ảnh uint8 không rỗng")
    if anh.ndim == 2:
        return anh.astype(float)
    if anh.ndim == 3 and anh.shape[2] == 3:
        return anh @ [0.299, 0.587, 0.114]
    raise ValueError("Cần ảnh xám hoặc RGB")


def ghep_sang(anh, y, moi):
    if anh.ndim == 2:
        return u8(moi)
    return u8(anh + (moi - y)[:, :, None])


# Chương 2. Các phép xử lý trực tiếp trên kênh sáng
def can_bang_histogram(y):
    muc = u8(y)
    hist = np.bincount(muc.ravel(), minlength=256)
    cdf = hist.cumsum()
    dau = cdf[hist > 0][0]
    if dau == y.size:
        return y.copy()
    bang = 255.0 * (cdf - dau) / (y.size - dau)
    return bang[muc]


def gaussian(y):
    # Nhân nhị thức 3x3 xấp xỉ Gaussian, tách theo hàng và cột.
    p = np.pad(y.astype(float), 1, mode="edge")
    tmp = (p[:, :-2] + 2*p[:, 1:-1] + p[:, 2:]) / 4
    return (tmp[:-2] + 2*tmp[1:-1] + tmp[2:]) / 4


# Chương 3. DFT trực tiếp theo hàng và cột, phù hợp ảnh nhỏ
def ma_tran_dft(n):
    k = np.arange(n)
    return np.exp(-2j*np.pi*np.outer(k, k)/n)


def phan_tich(y, d0=15):
    """Trả về phổ log, thành phần thấp và cao có dấu."""
    if d0 <= 0:
        raise ValueError("d0 phải dương")
    h, w = y.shape
    A, B = ma_tran_dft(h), ma_tran_dft(w)
    F = A @ y @ B.T
    tam = (h//2, w//2)
    Fc = np.roll(F, tam, axis=(0, 1))
    i, j = np.ogrid[:h, :w]
    D2 = (i-h//2)**2 + (j-w//2)**2
    H = np.exp(-D2 / (2*d0**2))

    def idft(G):
        G = np.roll(G, (-(h//2), -(w//2)), axis=(0, 1))
        return (A.conj().T @ G @ B.conj()).real / (h*w)

    return np.log1p(abs(Fc)), idft(Fc*H), idft(Fc*(1-H))
