# MixNext (MusicRecSys)

Gợi ý bài hát tiếp theo vừa hợp gu người nghe vừa chuyển mượt từ bài đang phát (transition-aware playlist continuation). Bài tập lớn môn IT4613. Đặc tả ở `Spec dự án MixNext.md`, thuật ngữ ở `GLOSSARY.md`, các quyết định khó đảo ngược ở `docs/adr/`, định dạng file bàn giao ở `docs/data-contract.md`.

## Cấu trúc repo

```text
src/
├── data/        # ghép, lọc, chia train/val/test; schema và dữ liệu giả
├── features/    # BPM, Camelot, energy
├── audio/       # nghe thử chuyển bài: âm thanh tổng hợp (synth), crossfade, đọc bài mẫu (clips); chuẩn bị bài mẫu FMA (samples, analyze)
├── models/      # baseline (popularity, item_knn), mô hình gu (als, item2vec, sasrec/), vector phiên (session), embedding_runner (chọn tham số, CLI)
├── rerank/      # điểm mix theo luật (mix_rule), điểm mix học (mix_learned; huấn luyện ở mix_learned_train), so sánh hai điểm (mix_compare), xếp lại theo α (combine)
└── eval/        # độ chính xác (accuracy, run), độ mượt (smoothness)
notebooks/       # chạy trên Kaggle: clone repo rồi gọi hàm trong src/; template.ipynb là notebook mẫu
tests/           # pytest
app/             # app Streamlit: main.py (giao diện), player.py (hàng đợi theo α, so sánh, cold-start), charts.py (vòng Camelot, biểu đồ), config.toml (đường dẫn dữ liệu)
app/audio_samples/  # 8 bài mẫu FMA (WAV, samples.json, README ghi công) cho nghe thử chuyển bài; tạo bằng python -m src.audio.samples
artifacts/       # file cho app, lấy từ Kaggle, không commit
reports/         # đề xuất đề tài, hình và bảng kết quả
data/            # dữ liệu ở máy (raw, processed), không commit
```

## Cài đặt

Python 3.10+ cho phần huấn luyện và test; riêng app cần Python 3.11+ (đọc config bằng `tomllib`).

```bash
pip install -r requirements.txt   # gói đã chốt trên Kaggle (#2)
pip install -e .                  # package src/ (pyproject.toml); không cài thêm gói phụ thuộc
python -m pytest -q               # chạy được cả khi chưa có dữ liệu thật
python -m src.data.fake --out data/fake   # dữ liệu giả theo data-contract để thử code
```

## Chạy app

App Streamlit (Demo v2, #21, #28) chạy trên laptop, không cần mạng, cần Python 3.11+ và không cần torch. App đọc `artifacts/` (#20):

- **Đầu vào:** một playlist test, hoặc tự chọn 3 bài tìm theo tên bài/nghệ sĩ, không cần gõ dấu (cold-start).
- **Tab Nghe:** bài đang phát kèm vòng Camelot tô sáng các tông mix được, hàng đợi top-10 (điểm gu, điểm mix, một dòng giải thích), **tự chọn bài tiếp theo** (app không tự phát), lịch sử, quay lại, bắt đầu lại.
- **Nghe trên Spotify:** khung phát nhúng của Spotify (`open.spotify.com/embed/track/<track_id>`, không cần API key) phát bài đang phát; nút **Nghe** ở mỗi dòng hàng đợi và ô chọn ở lịch sử nạp bài khác vào khung mà không đổi phiên. Cần mạng; chưa đăng nhập Spotify trên trình duyệt thì chỉ nghe được đoạn khoảng 30 giây. Tắt bằng công tắc **Trình phát Spotify** ở thanh bên khi demo không mạng.
- **Điểm mix:** chuyển giữa mix theo luật và mix học; α tự về giá trị của từng loại trong `mix_params.json` (do #25 chọn), kéo α để thấy đánh đổi.
- **Tab So sánh:** playlist baseline (chỉ theo gu) cạnh playlist MixNext, cùng nối tiếp phiên hiện tại 10 bài, kèm tỉ lệ cặp mix được và biểu đồ BPM, năng lượng theo thứ tự bài (Plotly).
- **Tab Nghe thử chuyển bài (#34):** crossfade giữa 8 bài mẫu thật của Free Music Archive (CC BY, CC BY-SA, ghi công trong `app/audio_samples/README.md`) kèm điểm mix theo luật, để nghe cặp điểm cao chuyển mượt và cặp điểm thấp nghe gãy. Bài mẫu nằm sẵn trong repo; tạo lại bằng `python -m src.audio.samples --out app/audio_samples` (cần mạng và `pip install soundfile`, chỉ bước này cần, app thì không). Âm thanh tổng hợp từ BPM, tông, năng lượng (`Player.transition_audio`) vẫn còn trong code nhưng không hiện trên giao diện.

```bash
pip install -r app/requirements.txt
# một lần, ở thư mục gốc repo: tạo artifacts/
python -m src.export_artifacts --input <thư mục đã tải từ Kaggle> --out artifacts   # bản thật (#20)
python -m src.export_artifacts --fake --out artifacts                            # hoặc dữ liệu giả để thử
streamlit run app/main.py                 # ở thư mục gốc repo, rồi mở http://localhost:8501
```

Đường dẫn `artifacts/` nằm trong `app/config.toml` (tương đối theo thư mục `app/`). Muốn dùng file config khác thì đặt biến môi trường `MIXNEXT_CONFIG`. Chạy từ thư mục gốc repo để Streamlit đọc `.streamlit/config.toml` (tắt thống kê sử dụng, không hỏi email): app không cần mạng.

## Chạy lại pipeline trên Kaggle

Mỗi notebook clone repo từ GitHub và gọi hàm trong `src/`. Từ notebook 02 trở đi, output được đăng thành một Kaggle Dataset có phiên bản, và bước sau Add Input bộ của bước trước. Khi tạo notebook mới, chép `notebooks/template.ipynb`: ô đầu tiên là đoạn bootstrap.

| notebook | ticket | input | output |
| --- | --- | --- | --- |
| `00_env_check` | #2 | không cần | không ghi file; kiểm tra môi trường và in khối `requirements.txt` |
| `01_coverage` | #1 | `himanshuwagh/spotify-million`, `krishsharma0413/2-million-songs-from-mpd-with-audio-features` | `coverage.json` (không đăng Dataset); đo độ phủ ghép |
| `02_build` | #5 | như notebook 01 | Dataset `mixnext-processed`: `sessions_raw.parquet`, `tracks_raw.parquet`, `build_log.json` |
| `03_split` | #6, #7 | `mixnext-processed` | Dataset `titeohihi/mixnext-splited`: `tracks.parquet`, `sessions.parquet`, `eval_targets.parquet`, `split_report.json` |
| `04_baselines` | #9 | `titeohihi/mixnext-splited` | Dataset `mixnext-candidates`: ứng viên của Popularity và item-kNN liền kề |
| `05_als` | #14 | `titeohihi/mixnext-splited` | Dataset `mixnext-embeddings`: ứng viên, embedding và `als_params.json` của ALS |
| `06_item2vec` | #15 | `titeohihi/mixnext-splited` | Dataset `mixnext-item2vec`: ứng viên, embedding và `item2vec_params.json` của item2vec |
| `07_sasrec` | #16 | `titeohihi/mixnext-splited` | Dataset `mixnext-sasrec`: ứng viên, checkpoint và báo cáo huấn luyện của SASRec. Cần **GPU** |
| `08_mix_learned` | #23 | `titeohihi/mixnext-splited` | Dataset `mixnext-mix-learned`: trọng số numpy của điểm mix học (`mix_learned.npz`) và báo cáo huấn luyện (`mix_learned.json`) |
| `09_onion_import` | #54 (mở rộng) | không cần; tải thẳng từ Zenodo record 15394646 | Dataset `mixnext-onion`: `onion/listening_events.parquet`, `onion/essentia.parquet`, `onion/import_log.json`, `onion/README.md` |
| `10_lastfm` | #55, #56 (mở rộng) | `mixnext-onion` | Dataset `mixnext-lastfm`: `lastfm/sessions.parquet` (phiên theo khoảng nghỉ 30 phút, chia theo user), `lastfm/lastfm_log.json`, `lastfm/tracks.parquet` (BPM, tông ước lượng, energy thay thế), `lastfm/tracks_log.json`, `lastfm/fig_lastfm_features.png` |
| `11_lastfm_mix` | #57 (mở rộng) | `titeohihi/mixnext-splited`, `mixnext-lastfm` | không đăng Dataset; `out/lastfm_mix/`: bảng E1–E3 cho MPD và last.fm (`summary.csv`, `results.json`) và hình cho báo cáo. Cần **GPU** (học điểm mix hai lần) |
| `12_learned_vs_rule` | #24 | `titeohihi/mixnext-splited`, `mixnext-mix-learned` | Không đăng Dataset: hình và bảng so sánh điểm mix học với luật cho báo cáo (`out/learned_vs_rule/`) |
| `13_sweep` | #19 | `titeohihi/mixnext-splited`, `mixnext-candidates` | Không đăng Dataset: `out/sweep_v1.csv` (độ chính xác và độ mượt theo α, α được chọn) và `out/fig_tradeoff_v1.png`; dán CSV vào PR, bảng và hình (vẽ lại bằng `--plot-only`) được commit vào `reports/` |
| `14_export_artifacts` | #20 | `titeohihi/mixnext-splited`, `mixnext-embeddings`, `mixnext-item2vec`, `mixnext-mix-learned`, `mixnext-grid` | Dataset `mixnext-artifacts`: mọi file app đọc (`artifacts/`), tải về và giải nén vào `artifacts/` của repo |
| `15_grid` | #25 | `titeohihi/mixnext-splited`, `mixnext-embeddings`, `mixnext-item2vec`, `mixnext-mix-learned` | Dataset `mixnext-grid`: `grid.csv` (21 bộ w × 11 α cho mix theo luật, 11 α cho mix học, trên 2.000 phiên val) và `mix_params.json` (cấu hình đã chọn); `grid.csv` được commit vào `reports/` |
| `16_main_table` | #26 | `titeohihi/mixnext-splited`, `mixnext-embeddings`, `mixnext-item2vec`, `mixnext-grid` | Không đăng Dataset: `main_runs.csv`, `main_table.csv` (bảng kết quả chính trên test, 3 lần chạy) và `fig_tradeoff.png`, commit vào `reports/`. Cần **GPU** |
| `17_ablation` | #27 | `titeohihi/mixnext-splited`, `mixnext-embeddings`, `mixnext-grid` | Không đăng Dataset: `ablation_runs.csv`, `ablation.csv` (bỏ lần lượt BPM, tông, năng lượng khỏi điểm mix theo luật, trên test, 3 lần chạy), commit `ablation.csv` vào `reports/` |

Bật Internet ở mọi notebook (để clone repo và `pip install`). Chỉ cần CPU, trừ notebook 07 (SASRec), 11 và 16 cần GPU. Các Dataset đều để **Private** vì sinh từ MPD.

**Bộ phụ last.fm (mở rộng #54–#57):** Music4All-Onion của Moscati, Parada-Cabaleiro, Deldjoo, Zangerle, Schedl (CIKM 2022), Zenodo record 15394646, DOI 10.5281/zenodo.15394646, giấy phép CC BY 4.0. Nhóm chỉ đổi định dạng và chọn cột.

Dataset tạo từ output của một notebook chỉ nhận version mới từ chính notebook đó. Vì vậy mỗi notebook 04–07 có một Dataset riêng; với mô hình có embedding, Dataset chứa cả ứng viên lẫn embedding của mô hình đó. Notebook nào cần ứng viên hay embedding thì Add Input các bộ cần dùng và tìm file theo tên bằng `Path("/kaggle/input").rglob(...)`; trong các bộ này file có tiền tố `out/`. Đường dẫn từng file trong các bộ 04–07 ghi ở mục Bố cục thư mục của [`docs/data-contract.md`](docs/data-contract.md).

## Môi trường

Huấn luyện chạy trên Kaggle (Python 3.13, CPU). Phiên bản gói chốt trong `requirements.txt`, đã thử bằng `notebooks/00_env_check.ipynb`.

- **implicit (ALS) không có sẵn trên Kaggle.** Notebook dùng ALS phải bật Internet và chạy `pip install implicit==0.7.3` trước khi import. Các gói khác (numpy, pandas, pyarrow, scipy, gensim, torch, pytest) có sẵn đúng phiên bản trong `requirements.txt`.
- **torch:** Kaggle cài bản CPU (`2.11.0+cpu`); `requirements.txt` ghi `torch==2.11.0` vì PyPI không có bản có đuôi `+cpu`. Trên Linux, `pip install torch==2.11.0` từ PyPI kéo theo bản CUDA (vài GB); máy không có GPU thì cài bản CPU trước: `pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu`.
- **Không dùng RecBole:** RecBole không cài được trên Python 3.13 (ADR 0002). SASRec sẽ được viết bằng PyTorch trong `src/models/sasrec` (#16).
- **scipy:** `requirements.txt` tự chọn 1.15.3 cho Python 3.10 và 1.16.3 cho 3.11 trở lên.
