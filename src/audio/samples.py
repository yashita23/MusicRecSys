"""Bài mẫu thật từ Free Music Archive (FMA) cho nghe thử chuyển bài (ticket #34, spec §8 mục 6).

    python -m src.audio.samples --out app/audio_samples --n 8

Chạy một lần, cần mạng và gói soundfile (giải mã mp3); app chỉ đọc kết quả (WAV và samples.json) nên vẫn chạy
không mạng, không cần gói mới.

1. Đọc fma_metadata/tracks.csv trong fma_metadata.zip và từng bài trong fma_small.zip (Defferrard và cộng sự, ISMIR
   2017) thẳng trên máy chủ bằng HTTP Range: chỉ tải phần cần, không tải cả bản zip 7,2 GB.
2. Chỉ lấy bài có giấy phép cho phép chỉnh sửa (CC BY, CC BY-SA, CC0, public domain; không NonCommercial, không
   NoDerivatives), mỗi thể loại một bài trước khi lặp thể loại.
3. Mỗi bài: lấy `seconds` giây ở giữa đoạn 30 giây, mono 22.050 Hz, WAV 16-bit; ước lượng BPM và tông Camelot
   (src/audio/analyze.py); energy là hạng phần trăm độ to (RMS) trong các bài mẫu, như energy thay thế của last.fm.
4. samples.json ghi tên bài, nghệ sĩ, thể loại, giấy phép và nguồn của từng bài; README.md trong cùng thư mục là
   phần ghi công đọc được, sinh từ cùng dữ liệu.
"""
from __future__ import annotations

import argparse
import io
import json
import urllib.request
import zipfile
from collections.abc import Callable
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd

from src.audio.analyze import estimate_bpm, estimate_camelot
from src.audio.crossfade import read_wav, to_wav
from src.audio.synth import SR
from src.features.onion import energy_proxy

FMA_SMALL_URL = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"
FMA_METADATA_URL = "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"
TRACKS_MEMBER = "fma_metadata/tracks.csv"
INDEX_FILE = "samples.json"
CREDITS_FILE = "README.md"
N_SAMPLES = 8
SECONDS = 20.0
SOURCE = "Free Music Archive, bộ fma_small (Defferrard và cộng sự, ISMIR 2017), https://github.com/mdeff/fma"
BLOCK = 1 << 20  # đọc theo khối 1 MB: đọc ZIP nhiều lần nhỏ liền nhau, gom lại cho ít request

Fetch = Callable[[int, int], bytes]  # (byte đầu, byte cuối, bao gồm) → bytes, như HTTP Range


class RangeFile(io.RawIOBase):
    """File chỉ đọc, tìm được, lấy byte theo khoảng qua fetch (HTTP Range hoặc giả lập), nhớ các khối đã tải."""

    def __init__(self, size: int, fetch: Fetch, block: int = BLOCK):
        self._size, self._fetch, self._block = size, fetch, block
        self._pos = 0
        self._cache: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def _block_at(self, index: int) -> bytes:
        if index not in self._cache:
            start = index * self._block
            self._cache[index] = self._fetch(start, min(start + self._block, self._size) - 1)
        return self._cache[index]

    def readinto(self, buffer) -> int:
        n = min(len(buffer), self._size - self._pos)
        if n <= 0:
            return 0
        out = bytearray()
        while len(out) < n:
            index, offset = divmod(self._pos + len(out), self._block)
            out += self._block_at(index)[offset : offset + n - len(out)]
        buffer[:n] = out
        self._pos += n
        return n


def http_range_file(url: str) -> RangeFile:
    """RangeFile trên một URL hỗ trợ HTTP Range."""
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        size = int(r.headers["Content-Length"])

    def fetch(start: int, end: int) -> bytes:
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()

    return RangeFile(size, fetch)


def allowed_license(title: str) -> bool:
    """Giấy phép cho phép cắt, ghép bài (crossfade là chỉnh sửa) và không giới hạn thương mại: CC BY, CC BY-SA, CC0,
    public domain. Không NonCommercial, không NoDerivatives."""
    t = str(title).lower()
    if "noncommercial" in t or "non-commercial" in t or "noderiv" in t or "no deriv" in t:
        return False
    return "attribution" in t or "cc0" in t or "creative commons zero" in t or "public domain" in t


def read_tracks_metadata(source) -> pd.DataFrame:
    """tracks.csv của FMA (hai dòng tiêu đề cột) → track_id, title, artist, genre, license, subset."""
    raw = pd.read_csv(source, index_col=0, header=[0, 1], low_memory=False)
    cols = {("track", "title"): "title", ("artist", "name"): "artist", ("track", "genre_top"): "genre",
            ("track", "license"): "license", ("set", "subset"): "subset"}
    out = raw[list(cols)].copy()
    out.columns = list(cols.values())
    out = out.rename_axis("track_id").reset_index()
    out["track_id"] = out["track_id"].astype(int)
    return out[["track_id", "title", "artist", "genre", "license", "subset"]]


def select_tracks(meta: pd.DataFrame, n: int = N_SAMPLES) -> pd.DataFrame:
    """n bài của fma_small có giấy phép cho phép, lần lượt mỗi thể loại một bài (thể loại và bài theo thứ tự track_id)."""
    ok = meta[(meta["subset"] == "small") & meta["license"].map(allowed_license)].sort_values("track_id")
    ok = ok.assign(turn=ok.groupby("genre", sort=False).cumcount())
    picked = ok.sort_values(["turn", "track_id"], kind="stable").head(n)
    return picked.drop(columns="turn").reset_index(drop=True)


def member_path(track_id: int) -> str:
    """Đường dẫn của bài trong fma_small.zip: fma_small/<3 chữ số đầu>/<track_id 6 chữ số>.mp3."""
    tid = f"{int(track_id):06d}"
    return f"fma_small/{tid[:3]}/{tid}.mp3"


def decode_mp3(data: bytes) -> tuple[np.ndarray, int]:
    """mp3 → (mẫu float, tần số lấy mẫu) bằng soundfile (libsndfile ≥ 1.1 đọc được mp3); chỉ cần khi chuẩn bị."""
    import soundfile  # nhập muộn: chỉ bước chuẩn bị cần, app không cần

    signal, sr = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=False)
    return np.asarray(signal), int(sr)


def _to_mono_sr(signal: np.ndarray, sr: int) -> np.ndarray:
    """Về mono, rồi đổi tần số lấy mẫu sang SR (lọc đa pha của scipy)."""
    from scipy.signal import resample_poly

    x = np.asarray(signal, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g)
    return x.astype(np.float32)


def _middle(signal: np.ndarray, seconds: float) -> np.ndarray:
    n = int(round(seconds * SR))
    if len(signal) <= n:
        return np.pad(signal, (0, n - len(signal)))
    start = (len(signal) - n) // 2
    return signal[start : start + n]


def prepare(out_dir: str | Path, n: int = N_SAMPLES, open_metadata: Callable[[], RangeFile] | None = None,
            open_audio: Callable[[], RangeFile] | None = None,
            decode: Callable[[bytes], tuple[np.ndarray, int]] = decode_mp3, seconds: float = SECONDS,
            log: Callable[[str], None] = print) -> pd.DataFrame:
    """Chọn n bài, ghi <track_id>.wav và samples.json vào out_dir; trả về bảng bài mẫu (không có cột audio)."""
    open_metadata = open_metadata or (lambda: http_range_file(FMA_METADATA_URL))
    open_audio = open_audio or (lambda: http_range_file(FMA_SMALL_URL))
    with zipfile.ZipFile(open_metadata()) as z, z.open(TRACKS_MEMBER) as f:
        meta = read_tracks_metadata(io.TextIOWrapper(f, encoding="utf-8"))
    picked = select_tracks(meta, n)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(open_audio()) as z:
        for track in picked.itertuples():
            signal, sr = decode(z.read(member_path(track.track_id)))
            clip = _middle(_to_mono_sr(signal, sr), seconds)
            peak = float(np.abs(clip).max())
            if peak > 0.99:
                clip = clip * (0.99 / peak)
            file = f"{track.track_id:06d}.wav"
            (out / file).write_bytes(to_wav(clip, SR))
            rows.append({"track_id": int(track.track_id), "file": file, "title": str(track.title),
                         "artist": str(track.artist), "genre": str(track.genre), "license": str(track.license),
                         "source": SOURCE, "url": f"https://freemusicarchive.org/search?quicksearch={track.track_id}",
                         "bpm": round(estimate_bpm(clip, SR), 1), "camelot": estimate_camelot(clip, SR),
                         "rms_db": float(20 * np.log10(np.sqrt(np.mean(clip.astype(float) ** 2)) + 1e-12))})
            log(f"{track.track_id}: {track.title} · {track.artist} ({track.license})")
    table = pd.DataFrame(rows)
    table["energy"] = energy_proxy(table["rms_db"]).round(3)
    table = table.drop(columns="rms_db")
    (out / INDEX_FILE).write_text(json.dumps(table.to_dict("records"), ensure_ascii=False, indent=2), encoding="utf-8")
    (out / CREDITS_FILE).write_text(credits(table, seconds), encoding="utf-8")
    return table


def credits(table: pd.DataFrame, seconds: float = SECONDS) -> str:
    """README ghi công cho thư mục bài mẫu: mỗi bài một dòng tên bài, nghệ sĩ, thể loại, giấy phép."""
    lines = [
        "# Bài mẫu thật cho nghe thử chuyển bài (#34)",
        "",
        f"Mỗi file là {seconds:.0f} giây ở giữa một bài của {SOURCE}, đổi sang mono 22.050 Hz. Chỉ lấy bài có giấy phép "
        "cho phép chỉnh sửa (CC BY, CC BY-SA, CC0, public domain). BPM và tông Camelot trong `samples.json` là ước lượng "
        "từ audio (`src/audio/analyze.py`), năng lượng là hạng độ to trong các bài mẫu.",
        "",
        "Tạo lại: `python -m src.audio.samples --out app/audio_samples` (cần mạng và gói soundfile).",
        "",
        "| track_id (FMA) | Bài | Nghệ sĩ | Thể loại | Giấy phép |",
        "| --- | --- | --- | --- | --- |",
    ]
    lines += [f"| {r.track_id} | {r.title} | {r.artist} | {r.genre} | {r.license} |" for r in table.itertuples()]
    return "\n".join(lines) + "\n"


def load_samples(folder: str | Path | None) -> pd.DataFrame:
    """samples.json kèm cột audio (mẫu float32 ở SR); folder None hoặc không có samples.json thì bảng rỗng."""
    index = Path(folder) / INDEX_FILE if folder is not None else None
    if index is None or not index.is_file():
        return pd.DataFrame(columns=["track_id", "file", "title", "artist", "genre", "license", "source", "url",
                                     "bpm", "camelot", "energy", "audio"])
    table = pd.DataFrame(json.loads(index.read_text(encoding="utf-8")))
    audio = []
    for file in table["file"]:
        signal, sr = read_wav((index.parent / file).read_bytes())
        if sr != SR:
            raise ValueError(f"{file}: tần số lấy mẫu {sr}, cần {SR}")
        audio.append(signal)
    return table.assign(audio=audio)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description="Chuẩn bị bài mẫu thật từ FMA cho nghe thử chuyển bài (#34)")
    ap.add_argument("--out", default="app/audio_samples")
    ap.add_argument("--n", type=int, default=N_SAMPLES)
    ap.add_argument("--seconds", type=float, default=SECONDS)
    args = ap.parse_args(argv)
    table = prepare(args.out, args.n, seconds=args.seconds)
    print(table[["track_id", "title", "artist", "genre", "license", "bpm", "camelot", "energy"]].to_string(index=False))
    return table


if __name__ == "__main__":
    main()
