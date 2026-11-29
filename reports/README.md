# reports/

Tài liệu nộp và hình, bảng kết quả cho báo cáo và slide (spec §13, §14): đề xuất đề tài (#10), đường đánh đổi (#19), grid search (#25), bảng kết quả chính (#26), ablation (#27).

- `proposal.tex` → `proposal.pdf`: đề xuất đề tài 1 trang (#10, spec §14). Biên dịch bằng XeLaTeX: `tectonic reports/proposal.tex` (Tectonic tự tải gói khi cần) hoặc upload lên Overleaf và chọn compiler XeLaTeX.
- `report/`: báo cáo bài tập lớn, 6 mục theo L0 (#22 khung, #29 nội dung). Ai viết mục nào và cách biên dịch: `report/README.md`.
- `grid.csv`: grid search (w, α) trên 2.000 phiên val với ALS (#25, notebook 15): 21 bộ w × 11 α cho mix theo luật, 11 α cho mix học; cột `chosen` đánh dấu cấu hình ghi vào `artifacts/mix_params.json`. Chép từ output Kaggle sau khi chạy.
- `main_table.csv`, `fig_tradeoff.png`: bảng kết quả chính trên test (#26, notebook 16): 7 cấu hình (2 baseline và 3 mô hình gu chỉ theo gu, ALS + mix theo luật, ALS + mix học ở cấu hình #25), trung bình ± độ lệch chuẩn qua 3 lần chạy; hình là đường đánh đổi trên val (grid.csv) kèm các điểm test. Chép từ output Kaggle sau khi chạy. `fig_tradeoff_v1.png` là bản đầu (#19).
- `ablation.csv`: ablation điểm mix theo luật trên test (#27, notebook 17): bỏ lần lượt BPM, tông, năng lượng (chuẩn hóa lại w, giữ α của #25), kèm hai dòng mốc ALS không mix và đủ luật; trung bình ± độ lệch chuẩn qua 3 lần chạy.
- `demo_script.md`: kịch bản demo 5 phút (#28): playlist chọn trước, thao tác, ý cần nói, ảnh chụp cần lưu vào `report/img/`.
- `slides.md`: slide trình bày 15 phút (#30): link deck, dàn ý bấm giờ theo người nói A/B/C, checklist tập dượt và video demo dự phòng.
- `report.pdf`: báo cáo bài tập lớn 6 mục (#29), biên dịch từ `report/` (xem `report/README.md`).
