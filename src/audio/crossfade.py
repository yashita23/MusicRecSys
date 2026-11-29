"""Crossfade đoạn cuối bài này sang đoạn đầu bài kế, và đọc/ghi WAV 16-bit mono (ticket #34).

Chỉ dùng numpy và thư viện chuẩn (wave), để app phát được mà không cần thêm gói hay mạng.
"""
from __future__ import annotations

import io
import wave

import numpy as np

TAIL_SECONDS = 6.0     # nghe bao nhiêu giây cuối bài đang phát
HEAD_SECONDS = 8.0     # và bao nhiêu giây đầu bài kế
OVERLAP_SECONDS = 3.0  # trong đó chồng lên nhau bao lâu


def crossfade(a: np.ndarray, b: np.ndarray, sr: int, overlap_s: float = OVERLAP_SECONDS) -> np.ndarray:
    """a rồi b, đoạn chồng dài overlap_s giây (không quá độ dài a hay b) với crossfade giữ độ to (equal-power):
    a nhân cos, b nhân sin của cùng một góc 0 → π/2. Kết quả float32, cắt về [−1, 1]."""
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    n = min(int(round(overlap_s * sr)), len(a), len(b))
    if n == 0:
        return np.concatenate([a, b])
    angle = np.linspace(0.0, np.pi / 2, n, dtype=np.float64)
    middle = a[len(a) - n:] * np.cos(angle) + b[:n] * np.sin(angle)
    out = np.concatenate([a[: len(a) - n], middle.astype(np.float32), b[n:]])
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def transition(a: np.ndarray, b: np.ndarray, sr: int, tail_s: float = TAIL_SECONDS, head_s: float = HEAD_SECONDS,
               overlap_s: float = OVERLAP_SECONDS) -> np.ndarray:
    """tail_s giây cuối của a crossfade sang head_s giây đầu của b: đoạn nghe thử một lần chuyển bài."""
    tail = np.asarray(a)[-int(round(tail_s * sr)):]
    head = np.asarray(b)[: int(round(head_s * sr))]
    return crossfade(tail, head, sr, overlap_s)


def to_wav(signal: np.ndarray, sr: int) -> bytes:
    """WAV PCM 16-bit mono (đưa thẳng vào st.audio)."""
    pcm = np.round(np.clip(np.asarray(signal, dtype=np.float64), -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    """(mẫu float32 trong [−1, 1], tần số lấy mẫu) của WAV PCM 16-bit; nhiều kênh thì lấy trung bình."""
    with wave.open(io.BytesIO(data), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"chỉ đọc WAV 16-bit, file này {8 * w.getsampwidth()}-bit")
        channels, sr = w.getnchannels(), w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32767
    return pcm.reshape(-1, channels).mean(axis=1).astype(np.float32), sr
