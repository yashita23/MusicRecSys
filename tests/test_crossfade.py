"""Âm thanh cho chuyển bài (ticket #34, spec §8 mục 6): đoạn tổng hợp từ đặc trưng, crossfade, WAV."""
import numpy as np
import pytest

from src.audio.crossfade import crossfade, read_wav, to_wav
from src.audio.synth import SR, synth_clip


def frame_rms(x: np.ndarray, sr: int, hop_s: float = 0.01) -> np.ndarray:
    hop = int(hop_s * sr)
    return np.sqrt(np.add.reduceat(x.astype(float) ** 2, np.arange(0, len(x), hop)) / hop)


@pytest.mark.parametrize("bpm", [90.0, 124.0, 150.0])
def test_a_synthetic_clip_has_the_requested_length_and_a_beat_every_60_over_bpm_seconds(bpm):
    clip = synth_clip(bpm, "8A", 0.6, seconds=6.0)
    assert clip.dtype == np.float32 and clip.shape == (int(6.0 * SR),)
    assert np.abs(clip).max() <= 1.0
    rms = frame_rms(clip, SR)
    # khung 10 ms to nhất trong mỗi nhịp phải rơi đúng đầu nhịp (tiếng trống), lệch ≤ 20 ms
    period = 60.0 / bpm
    for k in range(int(5.5 / period)):
        start, end = int(k * period / 0.01), int((k + 1) * period / 0.01)
        peak_time = (start + int(np.argmax(rms[start:end]))) * 0.01
        assert abs(peak_time - k * period) <= 0.02


def test_higher_energy_sounds_louder():
    quiet, loud = synth_clip(120, "8B", 0.2), synth_clip(120, "8B", 0.9)
    assert np.sqrt(np.mean(loud.astype(float) ** 2)) > 1.5 * np.sqrt(np.mean(quiet.astype(float) ** 2))


def test_crossfade_keeps_the_start_of_a_and_the_end_of_b_and_overlaps_the_middle():
    sr = 1000
    a, b = np.full(3000, 0.5, np.float32), np.full(2000, -0.5, np.float32)
    out = crossfade(a, b, sr, overlap_s=1.0)
    assert out.shape == (3000 + 2000 - 1000,)
    np.testing.assert_array_equal(out[:2000], a[:2000])
    np.testing.assert_array_equal(out[-1000:], b[-1000:])
    middle = out[2000:3000]
    assert middle[0] == pytest.approx(0.5, abs=0.01) and middle[-1] == pytest.approx(-0.5, abs=0.01)
    assert np.abs(out).max() <= 1.0


def test_equal_power_crossfade_keeps_the_loudness_of_two_unrelated_signals():
    rng = np.random.default_rng(0)
    a, b = (rng.uniform(-0.5, 0.5, 4000).astype(np.float32) for _ in range(2))
    out = crossfade(a, b, 1000, overlap_s=2.0)
    rms = lambda x: np.sqrt(np.mean(x.astype(float) ** 2))  # noqa: E731
    assert rms(out[2000:4000]) == pytest.approx(rms(a), rel=0.1)  # không hụt ở giữa như crossfade tuyến tính


def test_wav_round_trip_keeps_rate_and_samples_to_16_bit_precision():
    clip = synth_clip(100, "3B", 0.5, seconds=1.0)
    data = to_wav(clip, SR)
    assert data[:4] == b"RIFF"
    back, sr = read_wav(data)
    assert sr == SR and back.shape == clip.shape
    np.testing.assert_allclose(back, clip, atol=1 / 32767 + 1e-6)


def test_two_alike_clips_do_not_clip_when_their_overlap_adds_up():
    # Cùng tông, cùng BPM, to hết cỡ: phần chồng cộng cùng pha có thể vượt 1; phải hạ cả đoạn thay vì cắt đỉnh.
    clip = synth_clip(124, "8A", 1.0, seconds=6.0)
    out = crossfade(clip, clip, SR, overlap_s=6.0)  # chồng cả đoạn: trùng pha hoàn toàn, cos + sin tới √2
    assert np.abs(out).max() <= 0.99
    assert np.sum(np.abs(out) >= 0.99) <= 1  # không có đoạn đỉnh bị phẳng


def test_transition_wav_is_the_tail_of_a_into_the_head_of_b():
    from src.audio.crossfade import HEAD_SECONDS, OVERLAP_SECONDS, TAIL_SECONDS, transition_wav

    a, b = synth_clip(100, "3B", 0.5, seconds=10.0), synth_clip(140, "9A", 0.5, seconds=10.0)
    back, sr = read_wav(transition_wav(a, b, SR))
    assert sr == SR and len(back) == int((TAIL_SECONDS + HEAD_SECONDS - OVERLAP_SECONDS) * SR)
