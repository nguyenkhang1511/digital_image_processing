# Xưởng Ảnh

## Chạy trên Windows

Giải nén cả thư mục rồi mở Mo_ung_dung.cmd, hoặc chạy main.py bằng Python 3.13 đang dùng trong VS Code. Môi trường Python cần Tkinter và các gói trong requirements.txt. Các gói phụ thuộc giống bản phục chế trước.

## Phục chế ảnh cũ

- Mở ảnh và chọn Tự động phục chế để giảm chấm nhiễu, dò vết xước mảnh, mảng bong và mạng nứt phân nhánh.
- Để sửa cục bộ, dùng Khoanh chữ nhật hoặc Cọ vùng hỏng trên ảnh bên trái. Khung đỏ là vùng cần sửa hoặc phạm vi tìm kiếm.
- Gợi ý nguồn LBPH tìm mảng sạch tương tự về màu và kết cấu, đánh dấu nguồn bằng khung vàng và hiện kết quả xem trước.
- Quét vùng hư nặng chọn các pixel nghi bị hỏng trong vùng khoanh rồi hiện kết quả xem trước. Chọn Nứt mảnh cho đường nứt, Vết sáng hoặc Vết tối cho các mảng tương ứng. Lấy mẫu màu bong tùy chọn bằng cách bấm lên điểm vết hỏng.
- Khi chưa khoanh vùng, hai nút chọn công cụ Khoanh chữ nhật và hiện hướng dẫn dưới nút áp dụng.
- Gamma, Cân bằng histogram và Unsharp Masking có cả mũi tên tăng giảm và nhập số trực tiếp. Các ô chấp nhận dấu chấm hoặc dấu phẩy thập phân. Khoảng hỗ trợ lần lượt là 0,45–2, 0–0,55 và 0–0,7. Bấm Áp dụng phục chế sau khi đổi giá trị.
- Phổ Fourier và Phân loại LBPH/SVM nằm ở phần Phân tích trong thanh công cụ cuộn.

## Xóa vật thể

1. Mở ảnh và chuyển sang **Xóa vật thể**. Ở chế độ **Chủ thể**, bấm trái để chọn, bấm phải để thêm điểm. Giữ Shift và bấm trái để loại nền. Giữ Ctrl và bấm trái lên vật dính trong vùng chọn để tách nhãn. Bấm trực tiếp lên vùng màu để đổi nhãn cần xóa.
2. **Seed** lan theo độ chênh màu từ điểm bấm. Dùng thanh trượt hoặc mũi tên để chỉnh độ lan, độ chênh và bán kính cọ. **Cọ tô** thêm vùng xóa, **Cọ tẩy** bỏ dấu. Ứng dụng tự bảo vệ các nhãn khác.
3. Khung bên phải tự hiện nhãn tách nền. Bấm **Lưu nhãn PNG** cạnh **Xóa vùng chọn** để lưu nhãn với nền trong suốt.
4. Kiểm tra vùng đỏ rồi bấm **Xác nhận và xóa**. Ứng dụng tự lấy mẫu nền xung quanh.
5. Khi cần sửa một phần, kéo khung trên nền sạch ở ảnh gốc bên trái và trên vùng đã xóa bên phải. Bấm **Điền phần này**, hoặc **Lùi một phần** để hoàn tác lần điền gần nhất. **Sửa lại mặt nạ** quay về vùng chọn trước khi vá.
6. Bấm **Hoàn tất** để so sánh ảnh gốc, mặt nạ và ảnh khôi phục. Chọn **Lưu kết quả** để xuất ảnh ở kích thước gốc.

Hai tab dùng chung ảnh đầu vào và giữ kết quả riêng. **Về ảnh gốc** đặt lại cả hai tab. Phần xử lý vật thể nằm trong project.py, giao diện Tkinter dùng main.py và ui_layout.py. Thư mục Anh_thu chứa ảnh thử phục chế.
