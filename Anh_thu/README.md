# Bốn ảnh thử phục chế

Mỗi thư mục có `Dau_vao.png`, `Ket_qua.png` và `Mat_na_dung.png`. Các ảnh trong bộ thử đều lấy từ thư mục ảnh của nhóm. Ba ảnh đầu có hư hỏng thật. Ảnh thứ tư là một vùng cắt từ ảnh thật được thêm nhiễu, xước và bong mô phỏng.

| Ảnh | Cách tái hiện bằng giao diện |
|---|---|
| `01_Vet_nut_that` | Để thử bản một lần bấm, mở `Dau_vao.png` rồi chọn **Tự động phục chế** với thông số mặc định. Đối chiếu với `Ket_qua_tu_dong.png`. Để thử cách quét có hướng dẫn, nhập `Vung_quet.png`, tắt **Giảm chấm sáng/tối**, đặt ngưỡng vết xước `12`, chọn **Nứt mảnh**, bấm **Quét vùng hư nặng** rồi **Áp dụng phục chế**. |
| `02_Mang_bong_nho` | Nhập `Mat_na_dung.png`, bật giảm chấm với ngưỡng `60`, dùng **Gợi ý nguồn LBPH** cho từng vùng nhỏ để thử ghép mảng nguồn. |
| `03_Anh_hu_nang` | Nhập `Mat_na_dung.png`, tắt giảm chấm, dùng **Gợi ý nguồn LBPH** cho từng vùng nhỏ để thử ghép mảng nguồn. Mặt nạ này được tạo bằng cách quét `Vung_quet.png` ở chế độ **Vết sáng**, ngưỡng `23`, lấy mẫu màu tại tọa độ ảnh `(388, 165)`. Bộ thử đã chừa vùng mắt, miệng và chữ ký. `Vung_bao_ve.png` ghi lại phần được bảo vệ khi quét. |
| `04_Nhieu_mo_phong` | Mở ảnh đầu vào, đặt ngưỡng chấm `43`, ngưỡng vết xước `32`, rồi bấm **Tự động phục chế**. `Tham_chieu.png` là vùng ảnh trước khi thêm hư hỏng mô phỏng. `Vung_quet.png` ghi các pixel đã được làm hỏng trong bài thử này. |

Giữ gamma `1.0`, histogram `0.0` và Unsharp Masking `0.0` để so sánh riêng bước sửa hư hỏng. Ảnh thật vẫn có thể còn vết ngoài mặt nạ, nhất là nơi lớp ảnh đã bong hẳn hoặc nền chồng lên hoa văn. Ảnh mô phỏng cho phép đo sai số ở pixel đã thêm hư hỏng, còn ba ảnh thật chỉ có thể đối chiếu trực quan với bản hỏng còn lại.

