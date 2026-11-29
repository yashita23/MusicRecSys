"""Đọc bài mẫu thật đã chuẩn bị (ticket #34): samples.json, các file WAV và phần ghi công.

App chỉ import module này (numpy, pandas, thư viện chuẩn); phần tải về, giải mã mp3 và ước lượng BPM, tông nằm ở
src/audio/samples.py, chỉ chạy khi chuẩn bị nên app chạy không mạng và không cần gói mới.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.audio.crossfade import read_wav
from src.audio.synth import SR

INDEX_FILE = "samples.json"
CREDITS_FILE = "README.md"
# Cột của samples.json, theo thứ tự (src/audio/samples.py ghi đúng các cột này)
SAMPLE_COLUMNS = ["track_id", "file", "title", "artist", "genre", "license", "license_url", "url", "source",
                  "bpm", "camelot", "energy"]
# energy của bài mẫu không phải energy của Spotify mà là energy thay thế (GLOSSARY): hạng độ to trong các bài mẫu
ENERGY_NOTE = ("năng lượng là energy thay thế: hạng phần trăm độ to (RMS) trong các bài mẫu, không cùng nghĩa với "
               "energy của Spotify")


def load_samples(folder: str | Path | None) -> pd.DataFrame:
    """samples.json kèm cột audio (mẫu float32 ở SR), track_id là chuỗi như mọi id bài trong app; folder None hoặc
    không có samples.json thì bảng rỗng có đủ cột."""
    index = Path(folder) / INDEX_FILE if folder is not None else None
    if index is None or not index.is_file():
        return pd.DataFrame(columns=[*SAMPLE_COLUMNS, "audio"])
    table = pd.DataFrame(json.loads(index.read_text(encoding="utf-8")))
    missing = [c for c in SAMPLE_COLUMNS if c not in table]
    if missing:
        raise ValueError(f"{index}: thiếu cột {missing}; chạy lại python -m src.audio.samples")
    audio = []
    for file in table["file"]:
        signal, sr = read_wav((index.parent / file).read_bytes())
        if sr != SR:
            raise ValueError(f"{file}: tần số lấy mẫu {sr}, cần {SR}")
        audio.append(signal)
    return table[SAMPLE_COLUMNS].assign(track_id=table["track_id"].astype(str), audio=audio)


def index_mtime(folder: str | Path | None) -> int:
    """Thời điểm sửa samples.json (0 nếu không có): khóa cache để app đọc lại khi bài mẫu đổi."""
    index = Path(folder) / INDEX_FILE if folder is not None else None
    return index.stat().st_mtime_ns if index is not None and index.is_file() else 0


def credits(table: pd.DataFrame, seconds: float, source: str) -> str:
    """README ghi công cho thư mục bài mẫu: mỗi bài tên bài, nghệ sĩ, link trang bài, giấy phép kèm link giấy phép,
    và các thay đổi đã làm (cắt, đổi định dạng; app còn crossfade)."""
    lines = [
        "# Bài mẫu thật cho nghe thử chuyển bài (#34)",
        "",
        f"Nguồn: {source}. Mỗi file là bản đã chỉnh sửa của bài gốc: lấy {seconds:.0f} giây ở giữa, đổi sang mono "
        f"{SR:,}".replace(",", ".") + " Hz, WAV 16-bit; trong app còn được crossfade với một bài mẫu khác. Chỉ lấy bài "
        "có giấy phép cho phép chỉnh sửa (CC BY, CC BY-SA, CC0, public domain); bản chỉnh sửa giữ nguyên giấy phép của "
        "bài gốc (bài CC BY-SA vẫn là CC BY-SA).",
        "",
        "BPM và tông Camelot trong `samples.json` là ước lượng từ audio (`src/audio/analyze.py`), có thể lệch gấp đôi "
        f"hay một nửa nhịp; {ENERGY_NOTE}.",
        "",
        "Tạo lại: `python -m src.audio.samples --out app/audio_samples` (cần mạng và gói soundfile).",
        "",
        "| track_id (FMA) | Bài | Nghệ sĩ | Thể loại | Giấy phép |",
        "| --- | --- | --- | --- | --- |",
    ]
    lines += [f"| {r.track_id} | [{r.title}]({r.url}) | {r.artist} | {r.genre} | [{r.license}]({r.license_url}) |"
              for r in table.itertuples()]
    return "\n".join(lines) + "\n"
