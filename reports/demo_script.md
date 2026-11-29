# Kịch bản demo 5 phút (#28, spec §8, §13 phần trình bày của C)

App: `streamlit run app/main.py` ở thư mục gốc repo, mở http://localhost:8501. Cần `artifacts/` thật (notebook 14): ALS, `mix_params.json` của #25 (luật α 0,6; mix học α 0,2), `mix_learned.npz`. Mở app trước khi lên trình bày (lần đầu đọc vector mất vài giây).

Playlist **303869** (Maroon 5, Bruno Mars) chọn trước vì cả hai loại mix đều hơn baseline rõ: tỉ lệ cặp mix được của 10 bài tiếp theo tăng 40 điểm % với mix theo luật và 20 điểm % với mix học (đo ngày 29/11/2026 trên 100 playlist demo; trung bình trên 100 playlist là +15,4 và +0,6 điểm %, nên mix học không phải playlist nào cũng hơn).

| Phút | Thao tác | Nói gì | Ảnh chụp cho báo cáo |
|---|---|---|---|
| 0:00–0:30 | Thanh bên: Đầu vào **Playlist test**, chọn **Playlist 303869**; Điểm mix **Mix theo luật** (α 0,6) | Seed là 5 bài đầu của một playlist test; bài cuối seed đang phát | |
| 0:30–1:30 | Tab **Nghe**: chỉ vào bài đang phát, vòng Camelot (tím: tông đang phát, xanh: tông mix được), bấm phát ở khung Spotify, hàng đợi top-10 với điểm gu, điểm mix, điểm cuối, dòng giải thích | Điểm cuối = α · gu + (1 − α) · mix; giải thích cho biết vì sao mix được | `img/app_listen.png` |
| 1:30–2:15 | Kéo α về 1 rồi về 0, rồi trả về 0,6 | α = 1: chỉ theo gu; α = 0: chỉ theo mix (cùng tông, BPM sát nhưng lạc gu); 0,6 là điểm #25 chọn (NDCG giảm ≤ 10% trên val) | |
| 2:15–2:45 | Bấm **Chọn** bài đầu hàng đợi, rồi bài thứ hai; xem **Lịch sử phiên**; bấm **Quay lại** | App chỉ gợi ý, người dùng tự chọn; hàng đợi tính lại theo bài vừa chọn | |
| 2:45–3:45 | Tab **So sánh** | Baseline (chỉ theo gu) cạnh MixNext, cùng nối tiếp phiên 10 bài: tỉ lệ cặp mix được, biểu đồ BPM và năng lượng (MixNext phẳng hơn) | `img/app_compare.png` |
| 3:45–4:15 | Điểm mix → **Mix học** (α tự về 0,2), vẫn ở tab So sánh | Điểm mix học không biết luật DJ, học từ cặp bài liền nhau trong playlist thật; cải thiện ít hơn luật nhưng giữ NDCG gần như nguyên (bảng chính #26) | `img/app_learned.png` |
| 4:15–5:00 | Đầu vào **Tự chọn 3 bài**: tìm `one more time` → chọn **One More Time · Daft Punk** (kết quả thứ hai), `get lucky` → **Get Lucky - Radio Edit · Daft Punk**, `instant crush` → **Instant Crush · Daft Punk**; bấm **Bắt đầu**, mở tab Nghe | Cold-start: phiên mới từ 3 bài bất kỳ, gợi ý tính trực tiếp từ embedding (vector phiên + numpy); hàng đợi toàn Daft Punk: bắt đúng gu | `img/app_coldstart.png` |

Ảnh chụp lưu vào `reports/report/img/` đúng tên ở cột cuối; `reports/report/sections/3_chuc_nang.tex` đã có chỗ cho từng ảnh (`\hinh{img/...}`).

Nếu lỗi giữa chừng: bấm **Bắt đầu lại** ở thanh bên, hoặc tải lại trang (phiên bắt đầu lại từ seed của playlist đang chọn).
