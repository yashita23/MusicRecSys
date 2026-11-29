"""Ước lượng BPM và tông Camelot của một đoạn âm thanh, chỉ bằng numpy (ticket #34).

Dùng một lần khi chuẩn bị bài mẫu thật (src/audio/samples.py), để mỗi bài mẫu có BPM, tông như bài trong danh mục và
điểm mix theo luật chấm được. App không gọi module này.

- BPM: phổ ngắn hạn (STFT) → đường khởi phát (spectral flux) → tự tương quan; lấy độ trễ có tương quan cao nhất trong
  khoảng 70–180 BPM sau khi nhân tiên nghiệm quanh 120 BPM (tránh nhầm nhịp gấp đôi), tinh chỉnh bằng nội suy parabol.
- Tông: chroma 12 nốt từ năng lượng phổ (khung dài 8.192 mẫu) trong 100–2.000 Hz (bỏ trống bass dưới 100 Hz), rồi Krumhansl–Schmuckler
  (src/features/onion.estimate_keys, dùng chung với bộ last.fm) → mã Camelot.
"""
from __future__ import annotations

import numpy as np

from src.features.camelot import camelot_code
from src.features.onion import estimate_keys

FRAME = 2048          # khung cho đường khởi phát (BPM)
HOP = 256
CHROMA_FRAME = 8192   # khung dài cho chroma: bin 2,7 Hz, đủ tách nốt cách nửa cung từ 100 Hz
MIN_BPM, MAX_BPM = 70.0, 180.0
CHROMA_LOW_HZ, CHROMA_HIGH_HZ = 100.0, 2000.0
PRIOR_BPM, PRIOR_OCTAVES = 120.0, 1.0  # tiên nghiệm nhịp: log-normal quanh 120 BPM, độ lệch một quãng tám
HALF_LAG_RATIO = 0.9  # nửa độ trễ có tương quan ≥ 90% đỉnh chính thì nhịp thật nhanh gấp đôi


def _stft_magnitude(signal: np.ndarray, frame: int = FRAME, hop: int = HOP) -> np.ndarray:
    """|STFT| với cửa sổ Hann, shape (số khung, frame // 2 + 1)."""
    x = np.asarray(signal, dtype=np.float64)
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    starts = np.arange(0, len(x) - frame + 1, hop)
    frames = np.stack([x[s : s + frame] for s in starts]) * np.hanning(frame)
    return np.abs(np.fft.rfft(frames, axis=1))


def estimate_bpm(signal: np.ndarray, sr: int) -> float:
    """BPM ước lượng trong [MIN_BPM, MAX_BPM]."""
    mag = _stft_magnitude(signal)
    flux = np.maximum(np.diff(np.log1p(mag), axis=0), 0).sum(axis=1)
    flux = flux - flux.mean()
    ac = np.correlate(flux, flux, mode="full")[len(flux) - 1 :]
    frame_rate = sr / HOP
    lo, hi = int(np.floor(60 * frame_rate / MAX_BPM)), int(np.ceil(60 * frame_rate / MIN_BPM))
    hi = min(hi, len(ac) - 2)
    # Độ trễ một nhịp hiếm khi trùng khung, nên đỉnh của nó bị chia cho hai khung liền nhau: so các độ trễ bằng cực
    # đại trong ±1 khung. Nhân với tiên nghiệm nhịp quanh 120 BPM (log-normal, độ rộng một quãng tám, như beat_track
    # của librosa) để chọn giữa nhịp và nhịp gấp đôi/một nửa, vốn có tương quan gần bằng nhau.
    lags = np.arange(lo, hi + 1)
    peak = np.maximum(np.maximum(ac[lags - 1], ac[lags]), ac[lags + 1])
    prior = np.exp(-0.5 * (np.log2(60 * frame_rate / lags / PRIOR_BPM) / PRIOR_OCTAVES) ** 2)
    best = int(lags[np.argmax(np.maximum(peak, 0) * prior)])
    lag = best - 1 + int(np.argmax(ac[best - 1 : best + 2]))
    # Tín hiệu tuần hoàn có tương quan ở hai nhịp gần bằng ở một nhịp, nên tiên nghiệm có thể chọn nhịp chậm một nửa.
    # Nhịp chậm thật thì giữa hai nhịp không có tiếng gõ: nửa độ trễ chỉ thắng khi tương quan ở đó gần bằng đỉnh chính.
    half = lag // 2
    if half - 1 >= lo:
        near = half - 1 + int(np.argmax(ac[half - 1 : half + 2]))
        if ac[near] >= HALF_LAG_RATIO * ac[lag]:
            lag = near
    left, mid, right = ac[lag - 1], ac[lag], ac[lag + 1]  # nội suy parabol quanh đỉnh
    denom = left - 2 * mid + right
    shift = 0.5 * (left - right) / denom if denom != 0 else 0.0
    return float(60 * frame_rate / (lag + shift))


def chroma(signal: np.ndarray, sr: int) -> np.ndarray:
    """Năng lượng 12 nốt (0 = Đô) cộng trên cả đoạn, từ các bin phổ trong CHROMA_LOW_HZ–CHROMA_HIGH_HZ."""
    mag = _stft_magnitude(signal, CHROMA_FRAME, CHROMA_FRAME // 2)
    freqs = np.fft.rfftfreq(CHROMA_FRAME, 1 / sr)
    keep = (freqs >= CHROMA_LOW_HZ) & (freqs <= CHROMA_HIGH_HZ)
    pitch_class = np.round(12 * np.log2(freqs[keep] / 440.0) + 69).astype(int) % 12
    energy = (mag[:, keep] ** 2).sum(axis=0)
    return np.bincount(pitch_class, weights=energy, minlength=12)


def estimate_camelot(signal: np.ndarray, sr: int) -> str:
    """Mã Camelot của tông ước lượng (Krumhansl–Schmuckler trên chroma)."""
    keys, modes, _ = estimate_keys(chroma(signal, sr)[None, :])
    return camelot_code(int(keys[0]), int(modes[0]))
