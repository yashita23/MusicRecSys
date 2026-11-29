"""Đoạn âm thanh tổng hợp từ đặc trưng của một bài (ticket #34, spec §8 mục 6).

MPD không có file nhạc, nên app nghe thử chuyển bài bằng một đoạn dựng từ chính các đặc trưng mà điểm mix theo luật
dùng: nhịp trống đúng BPM, hợp âm và một giai điệu theo thang âm của tông Camelot, độ to theo năng lượng. Nghe hai đoạn
nối nhau là nghe được vì sao cùng tông, BPM sát thì mượt, còn đổi tông hay lệch nhịp thì chỏi. Chỉ dùng numpy.
"""
from __future__ import annotations

import numpy as np

from src.features.camelot import camelot_code

SR = 22050                    # tần số lấy mẫu của mọi đoạn âm thanh trong app
A_PITCH_CLASS = 9             # La, khi 0 = Đô (quy ước của cột key và camelot_code)
A3_HZ = 220.0
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)  # thứ tự nhiên
# mã Camelot → (nốt chủ 0–11, mode 1 trưởng / 0 thứ)
CAMELOT_TO_KEY = {camelot_code(key, mode): (key, mode) for key in range(12) for mode in (0, 1)}


def _hz(pitch_class: int, octave_shift: int = 0) -> float:
    """Tần số nốt pitch_class trong quãng tám quanh La 220 Hz (Đô 130,8 Hz đến Si 246,9 Hz), dời octave_shift quãng tám."""
    return A3_HZ * 2.0 ** ((pitch_class - A_PITCH_CLASS) / 12 + octave_shift)


def synth_clip(bpm: float, camelot: str, energy: float, seconds: float = 8.0, sr: int = SR) -> np.ndarray:
    """Mảng float32 trong [−1, 1], dài round(seconds · sr) mẫu.

    - Trống: một nhịp mỗi 60 / bpm giây, tiếng kick 55 Hz tắt dần nhanh (to nhất ngay đầu nhịp).
    - Hợp âm nền: nốt chủ, quãng ba (trưởng hoặc thứ), quãng năm, quãng tám của tông Camelot.
    - Giai điệu: mỗi nhịp một nốt của thang âm (trưởng hoặc thứ tự nhiên), để ước lượng tông nhận ra đúng giọng.
    - Độ to: 0,25 + 0,7 · energy.
    """
    if camelot not in CAMELOT_TO_KEY:
        raise ValueError(f"mã Camelot không hợp lệ: {camelot!r}")
    if bpm <= 0:
        raise ValueError(f"BPM phải dương, đang là {bpm}")
    key, mode = CAMELOT_TO_KEY[camelot]
    n = int(round(seconds * sr))
    t = np.arange(n) / sr
    period = 60.0 / bpm
    beat = np.floor(t / period).astype(int)
    since_beat = t - beat * period

    kick = np.sin(2 * np.pi * 55.0 * since_beat) * np.exp(-since_beat / 0.06)

    third = 4 if mode == 1 else 3
    chord = sum(np.sin(2 * np.pi * _hz((key + step) % 12, (key + step) // 12) * t) for step in (0, third, 7, 12)) / 4

    scale = MAJOR_SCALE if mode == 1 else MINOR_SCALE
    notes = np.array([_hz((key + scale[i % len(scale)]) % 12, 1) for i in range(len(scale))])
    melody = np.sin(2 * np.pi * notes[beat % len(scale)] * t) * np.exp(-since_beat / (0.6 * period))

    mix = 0.6 * kick + 0.25 * chord + 0.15 * melody  # tổng hệ số 1 nên |mix| ≤ 1
    gain = 0.25 + 0.7 * float(np.clip(energy, 0.0, 1.0))
    return (gain * mix).astype(np.float32)
