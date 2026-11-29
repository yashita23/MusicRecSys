"""Bài mẫu thật từ Free Music Archive cho nghe thử chuyển bài (ticket #34): chọn theo giấy phép, đọc zip qua Range."""
import io
import json
import zipfile

import numpy as np
import pytest

from src.audio.analyze import estimate_bpm
from src.audio.crossfade import read_wav
from src.audio.clips import load_samples
from src.audio.samples import (
    RangeFile, allowed_license, member_path, prepare, read_tracks_metadata, select_tracks,
)
from src.audio.synth import SR, synth_clip


@pytest.mark.parametrize("title, ok", [
    ("Attribution 4.0 International (CC BY 4.0)", True),
    ("Attribution-ShareAlike 3.0 International", True),
    ("Creative Commons Zero (CC0)", True),
    ("Public Domain Mark 1.0", True),
    ("Attribution-NonCommercial-ShareAlike 3.0 International", False),  # NC: không dùng
    ("Attribution-NoDerivatives 4.0 International", False),             # ND: crossfade là chỉnh sửa
    ("Attribution-NonCommercial-NoDerivatives 4.0", False),
    ("", False),
])
def test_only_licenses_that_allow_editing_are_used(title, ok):
    assert allowed_license(title) is ok


def fma_csv(rows) -> str:
    """tracks.csv theo đúng bố cục của fma_metadata.zip: hai dòng tiêu đề cột rồi dòng tên chỉ mục."""
    head = ",artist,set,track,track,track\n,name,subset,genre_top,license,title\ntrack_id,,,,,\n"
    return head + "".join(f"{tid},{artist},{subset},{genre},{lic},{title}\n" for tid, artist, subset, genre, lic, title in rows)


ROWS = [
    (2, "AWOL", "small", "Hip-Hop", "Attribution 4.0 International (CC BY 4.0)", "Food"),
    (5, "AWOL", "small", "Hip-Hop", "Attribution 4.0 International (CC BY 4.0)", "This World"),
    (10, "Kurt Vile", "small", "Pop", "Attribution-NonCommercial 3.0", "Freeway"),
    (140, "Alec K. Redfearn", "small", "Folk", "Attribution-ShareAlike 3.0", "Queen Of The Wires"),
    (148, "Alec K. Redfearn", "medium", "Rock", "Attribution 4.0 International (CC BY 4.0)", "Ohio"),
    (182, "Abominog", "small", "Rock", "Creative Commons Zero (CC0)", "Waltz"),
]


def test_metadata_is_read_from_the_two_row_header_csv():
    meta = read_tracks_metadata(io.StringIO(fma_csv(ROWS)))
    assert list(meta.columns) == ["track_id", "title", "artist", "genre", "license", "subset"]
    assert meta.loc[meta["track_id"] == 140, "title"].item() == "Queen Of The Wires"


def test_selection_takes_allowed_small_subset_tracks_one_genre_at_a_time():
    meta = read_tracks_metadata(io.StringIO(fma_csv(ROWS)))
    picked = select_tracks(meta, n=3)
    assert len(picked) == 3
    assert set(picked["track_id"]) <= {2, 5, 140, 182}           # không NC, không ngoài fma_small
    assert picked["genre"].nunique() == 3                       # ba thể loại khác nhau trước khi lặp thể loại
    assert member_path(2) == "fma_small/000/000002.mp3" and member_path(140123) == "fma_small/140/140123.mp3"


def local_zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_a_member_is_read_from_a_zip_through_ranged_reads_only():
    rng = np.random.default_rng(0)  # byte ngẫu nhiên không nén được: zip lớn hơn nhiều so với một khối đọc
    payload = {f"fma_small/000/{i:06d}.mp3": rng.bytes(20_000) for i in range(30)}
    blob = local_zip(payload)
    asked = []

    def fetch(start: int, end: int) -> bytes:  # end bao gồm, như HTTP Range
        asked.append((start, end))
        return blob[start : end + 1]

    with zipfile.ZipFile(RangeFile(len(blob), fetch, block=4096)) as z:
        assert z.read("fma_small/000/000007.mp3") == payload["fma_small/000/000007.mp3"]
    assert sum(e - s + 1 for s, e in asked) < len(blob)  # không đọc cả file


def test_prepare_writes_trimmed_wav_clips_and_a_samples_index_with_features_and_credits(tmp_path):
    raw = "track_id,track_url,license_url\n" + "".join(
        f"{tid},https://freemusicarchive.org/music/a/b/t{tid},https://creativecommons.org/licenses/by/4.0/\n"
        for tid, *_ in ROWS)
    meta_zip = local_zip({"fma_metadata/tracks.csv": fma_csv(ROWS).encode(), "fma_metadata/raw_tracks.csv": raw.encode()})
    audio_zip = local_zip({member_path(tid): f"mp3 {tid}".encode() for tid, *_ in ROWS})
    sources = {"meta": meta_zip, "audio": audio_zip}
    bpm_of = {2: 96.0, 5: 120.0, 140: 132.0, 182: 104.0}

    def opener(name: str) -> RangeFile:
        blob = sources[name]
        return RangeFile(len(blob), lambda s, e: blob[s : e + 1])

    def decode(data: bytes) -> tuple[np.ndarray, int]:  # thay cho giải mã mp3: đoạn 30 s đã biết BPM, ở 44,1 kHz
        tid = int(data.decode().split()[1])
        return synth_clip(bpm_of[tid], "8A", 0.5, seconds=30.0, sr=44100), 44100

    samples = prepare(tmp_path, n=3, open_metadata=lambda: opener("meta"), open_audio=lambda: opener("audio"),
                      decode=decode, seconds=12.0)
    assert len(samples) == 3
    index = json.loads((tmp_path / "samples.json").read_text(encoding="utf-8"))
    assert [s["track_id"] for s in index] == list(samples["track_id"])
    for s in index:
        clip, sr = read_wav((tmp_path / s["file"]).read_bytes())
        assert sr == SR and len(clip) == int(12.0 * SR)
        assert s["bpm"] == pytest.approx(bpm_of[s["track_id"]], abs=2) and s["camelot"] == "8A"
        assert 0 < s["energy"] <= 1
        assert s["license"] and s["artist"] and "fma_small" in s["source"]
        assert s["url"] == f"https://freemusicarchive.org/music/a/b/t{s['track_id']}"
        assert s["license_url"].startswith("https://creativecommons.org/")
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")  # ghi công đọc được
    assert all(s["title"] in readme and s["url"] in readme and s["license_url"] in readme for s in index)
    loaded = load_samples(tmp_path)
    assert list(loaded["track_id"]) == [str(s["track_id"]) for s in index]  # id bài là chuỗi như trong app
    assert estimate_bpm(loaded.iloc[0]["audio"], SR) == pytest.approx(loaded.iloc[0]["bpm"], abs=2)
