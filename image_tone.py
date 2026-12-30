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
    p = np.pad(y.astype(float), 1, mode="edge")
    tmp = (p[:, :-2] + 2*p[:, 1:-1] + p[:, 2:]) / 4
    return (tmp[:-2] + 2*tmp[1:-1] + tmp[2:]) / 4
