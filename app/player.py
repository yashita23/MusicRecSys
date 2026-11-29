"""Logic của app, tách khỏi giao diện Streamlit để test được (#11, #21).

MixNext chỉ gợi ý: người dùng chọn bài tiếp theo trong hàng đợi, app không tự phát hay tự chuyển bài. Mỗi lần chọn,
bài đó nối vào cuối phiên và thành bài đang phát; vector phiên và top-100 ứng viên tính lại bằng numpy từ embedding
trong artifacts/ (SessionVectorTaste), rồi xếp lại theo α bằng rerank và điểm mix theo luật hoặc điểm mix học (#28).
Nghe thử chuyển bài (#34): crossfade hai đoạn tổng hợp từ BPM, tông, năng lượng của bài đang phát và bài kế, hoặc
hai bài mẫu thật (Free Music Archive) kèm điểm mix theo luật của cặp đó.
"""
from __future__ import annotations

import functools
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.audio.clips import load_samples
from src.audio.crossfade import transition_wav
from src.audio.synth import SR, synth_clip
from src.data.schema import N_CANDIDATES
from src.eval.smoothness import Smoothness, smoothness
from src.export_artifacts import Artifacts, load_artifacts
from src.features.track_features import TrackFeatures
from src.rerank.combine import TOP_K, MixScorer, rerank
from src.rerank.explain import explain
from src.rerank.generate import CHAIN_LENGTH, generate_chains
from src.rerank.mix_rule import MixWeights, RuleMix

TRACK_INFO = ["track_id", "track_name", "artist_name", "bpm", "camelot", "energy"]
RULE, LEARNED = "rule", "learned"  # loại điểm mix người dùng chọn trong app
BASELINE, MIXNEXT = "baseline", "MixNext"  # hai playlist của phần so sánh (spec §8 mục 4)
PLAYLIST_LABELS = {BASELINE: "Baseline (chỉ theo gu)", MIXNEXT: "MixNext"}
MIX_LABELS = {RULE: "Mix theo luật (DJ)", LEARNED: "Mix học (từ playlist thật)"}
CACHE_SESSIONS = 64  # số phiên giữ sẵn ứng viên: kéo α hay quay lại không phải tính lại
N_CUSTOM_SEED = 3    # cold-start: người dùng tự chọn đúng 3 bài làm seed (#28, spec §8 mục 5)
SEARCH_LIMIT = 20


def fold(text: str) -> str:
    """Chữ thường, bỏ dấu (é → e, đ → d): gõ "beyonce" hay "dem trang" vẫn tìm ra "Beyoncé", "Đêm Trăng"."""
    decomposed = unicodedata.normalize("NFKD", text.lower().replace("đ", "d"))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


@dataclass(frozen=True)
class Session:
    """Một phiên nghe trong app: seed (của playlist demo, hoặc 3 bài người dùng tự chọn khi playlist_id là None) cộng
    các bài người dùng đã chọn, theo thứ tự."""

    playlist_id: int | None
    tracks: tuple[str, ...]
    n_seed: int

    @property
    def chosen(self) -> tuple[str, ...]:
        return self.tracks[self.n_seed :]

    @property
    def current(self) -> str:
        return self.tracks[-1]

    def append(self, track_id: str) -> Session:
        return replace(self, tracks=self.tracks + (track_id,))

    def drop_last(self) -> Session:
        """Bỏ bài vừa chọn; đang ở seed thì giữ nguyên."""
        return self if not self.chosen else replace(self, tracks=self.tracks[:-1])


class Player:
    """Playlist demo, bài đang phát, hàng đợi theo α, và các thao tác chọn / quay lại / bắt đầu lại."""

    def __init__(self, artifacts: Artifacts):
        self._artifacts = artifacts
        self._taste = artifacts.taste_model()
        learned = artifacts.learned_mix()  # None nếu artifacts/ không có mix_learned.npz
        self._mixes: dict[str, MixScorer] = {RULE: artifacts.rule_mix(), **({LEARNED: learned} if learned else {})}
        self._info = artifacts.tracks[TRACK_INFO].set_index("track_id", drop=False)
        self._features = TrackFeatures.from_tracks(artifacts.tracks)
        # tên bài và nghệ sĩ đã bỏ dấu, chữ thường: tìm kiếm chỉ so chuỗi, không chuẩn hóa lại 130 nghìn bài mỗi lần gõ
        self._search_text = (artifacts.tracks["track_name"] + "\n" + artifacts.tracks["artist_name"]).map(fold)
        self._seeds = artifacts.demo.set_index("session_id")["seed_track_ids"].map(tuple)
        self._candidates: OrderedDict[tuple[str, ...], tuple[list[str], np.ndarray]] = OrderedDict()
        self._lock = threading.Lock()  # Player dùng chung giữa các tab (st.cache_resource)

    @classmethod
    def from_dir(cls, path: str | Path) -> Player:
        """Đọc artifacts/ bằng load_artifacts (#20): chỉ numpy và pandas."""
        return cls(load_artifacts(path))

    @property
    def playlists(self) -> list[int]:
        return sorted(int(sid) for sid in self._seeds.index)

    @property
    def mix_kinds(self) -> list[str]:
        """Các loại điểm mix có thể chọn: luôn có mix theo luật, mix học nếu artifacts/ có trọng số (#23)."""
        return list(self._mixes)

    def resolve_mix(self, mix: str | None) -> str:
        """Loại mix dùng được: mix học chỉ khi artifacts/ có trọng số, không thì (và lần đầu) là mix theo luật."""
        return mix if mix in self._mixes else RULE

    def has_own_alpha(self, mix: str) -> bool:
        """mix_params.json có α riêng cho loại mix này (mix học chưa có thì dùng tạm α của luật)."""
        return mix != LEARNED or self._artifacts.mix_params.learned_alpha is not None

    @property
    def rule_weights(self) -> MixWeights:
        """Trọng số của điểm mix theo luật trong mix_params.json (#25), dùng chung cho bài mẫu thật (#34)."""
        return self._artifacts.mix_params.rule_weights

    def default_alpha_for(self, mix: str) -> float:
        """α #25 chọn cho từng loại mix (mix_params.json); mix học chưa có α riêng thì dùng α của luật."""
        params = self._artifacts.mix_params
        return params.learned_alpha if mix == LEARNED and params.learned_alpha is not None else params.rule_alpha

    def _mix(self, mix: str) -> MixScorer:
        if mix not in self._mixes:
            raise ValueError(f"không có điểm mix {mix!r}: chỉ có {self.mix_kinds} (mix học cần mix_learned.npz trong artifacts/)")
        return self._mixes[mix]

    @property
    def model(self) -> str:
        return self._artifacts.model

    @property
    def tracks_with_vectors(self) -> list[str]:
        return self._artifacts.track_index["track_id"].tolist()

    def is_valid(self, session: Session) -> bool:
        """Phiên khớp artifacts đang dùng: mọi bài có trong danh mục, và với playlist demo thì playlist còn, seed như cũ
        (sau khi đổi artifacts)."""
        if not all(t in self._info.index for t in session.tracks):
            return False
        if session.playlist_id is None:
            return True
        return session.playlist_id in self._seeds.index and session.tracks[: session.n_seed] == self._seeds[session.playlist_id]

    def start(self, playlist_id: int) -> Session:
        seed = self._seeds[playlist_id]
        return Session(playlist_id, tuple(seed), len(seed))

    def search(self, query: str, limit: int = SEARCH_LIMIT) -> pd.DataFrame:
        """Bài có tên bài hoặc tên nghệ sĩ chứa query (không phân biệt hoa thường, không phân biệt dấu), nhiều lượt nghe
        trước, tối đa limit."""
        needle = fold(query.strip())
        tracks = self._artifacts.tracks
        if not needle:
            return tracks.iloc[0:0][[*TRACK_INFO, "n_occurrences"]]
        found = tracks.loc[self._search_text.str.contains(needle, regex=False), [*TRACK_INFO, "n_occurrences"]]
        return found.sort_values(["n_occurrences", "track_id"], ascending=[False, True], kind="stable").head(limit)

    def search_options(self, query: str, kept: Sequence[str]) -> list[str]:
        """Lựa chọn cho ô chọn bài cold-start: các bài đã chọn trước (còn trong danh mục) rồi kết quả tìm query, không trùng."""
        return list(dict.fromkeys([*(t for t in kept if t in self._info.index), *self.search(query)["track_id"]]))

    def session_for_playlist(self, current: Session | None, playlist_id: int) -> Session:
        """Phiên khi đầu vào là playlist test: giữ phiên hiện tại nếu cùng playlist và còn hợp lệ, không thì bắt đầu lại."""
        if current is not None and current.playlist_id == playlist_id and self.is_valid(current):
            return current
        return self.start(playlist_id)

    def custom_session(self, current: Session | None) -> Session | None:
        """Phiên khi đầu vào là tự chọn bài: phiên cold-start hiện tại nếu còn hợp lệ, None nếu chưa có (chờ chọn 3 bài)."""
        if current is not None and current.playlist_id is None and self.is_valid(current):
            return current
        return None

    def start_custom(self, track_ids: list[str]) -> Session:
        """Phiên cold-start từ đúng N_CUSTOM_SEED bài khác nhau người dùng tự chọn, theo thứ tự chọn (bài cuối đang phát)."""
        if len(track_ids) != N_CUSTOM_SEED or len(set(track_ids)) != N_CUSTOM_SEED:
            raise ValueError(f"cần đúng {N_CUSTOM_SEED} bài khác nhau, đang có {len(track_ids)} ({len(set(track_ids))} khác nhau)")
        unknown = [t for t in track_ids if t not in self._info.index]
        if unknown:
            raise ValueError(f"không có trong danh mục: {unknown}")
        return Session(None, tuple(track_ids), N_CUSTOM_SEED)

    def now_playing(self, session: Session) -> pd.Series:
        return self.track(session.current)

    def track(self, track_id: str) -> pd.Series:
        """Thông tin một bài: track_id, tên bài, nghệ sĩ, BPM, Camelot, năng lượng."""
        return self._info.loc[track_id]

    def _session_candidates(self, session: Session) -> tuple[list[str], np.ndarray]:
        """Top-100 ứng viên của phiên (không có bài nào đã trong phiên); nhớ theo phiên để kéo α chỉ phải xếp lại."""
        key = session.tracks
        with self._lock:
            if key in self._candidates:
                self._candidates.move_to_end(key)
                return self._candidates[key]
        found = self._taste.candidates(list(key), k=N_CANDIDATES)
        with self._lock:
            self._candidates[key] = found
            if len(self._candidates) > CACHE_SESSIONS:
                self._candidates.popitem(last=False)
        return found

    def queue(self, session: Session, alpha: float, k: int | None = TOP_K, mix: str = RULE) -> pd.DataFrame:
        """Hàng đợi top-k (k=None: cả 100 ứng viên) xếp theo điểm cuối với loại điểm mix đã chọn, kèm thông tin bài và
        một dòng giải thích."""
        ids, taste = self._session_candidates(session)
        ranked = rerank(ids, taste, session.current, self._mix(mix), alpha, k)
        info = self._info.loc[ranked["track_id"]].reset_index(drop=True).drop(columns="track_id")
        out = pd.concat([ranked, info], axis=1)
        playing = self.now_playing(session)
        out["explanation"] = [explain(playing, row) for row in info.to_dict("records")]
        return out

    def choose(self, session: Session, track_id: str, alpha: float, mix: str = RULE) -> Session:
        """Người dùng chọn track_id trong hàng đợi hiện tại (ở α và loại mix đang dùng): nối vào phiên, thành bài đang phát."""
        if track_id not in set(self.queue(session, alpha, mix=mix)["track_id"]):
            raise ValueError(f"{track_id} không có trong hàng đợi hiện tại: chỉ chọn được bài trong hàng đợi")
        return session.append(track_id)

    def back(self, session: Session) -> Session:
        """Bỏ bài vừa chọn; đang ở seed thì giữ nguyên."""
        return session.drop_last()

    def restart(self, session: Session) -> Session:
        """Về đầu phiên: seed của playlist demo, hoặc đúng các bài đã tự chọn."""
        if session.playlist_id is None:
            return Session(None, session.tracks[: session.n_seed], session.n_seed)
        return self.start(session.playlist_id)

    def _chain_table(self, track_ids: list[str]) -> pd.DataFrame:
        """Thông tin bài theo thứ tự, step 0, 1, …, kèm giải thích bước chuyển từ bài trước (bài đầu để trống)."""
        info = self._info.loc[track_ids].reset_index(drop=True)
        records = info.to_dict("records")
        explanations = [""] + [explain(a, b) for a, b in zip(records, records[1:])]
        return info.assign(step=np.arange(len(info)), explanation=explanations)

    def compare(self, session: Session, alpha: float, mix: str = RULE, length: int = CHAIN_LENGTH) -> pd.DataFrame:
        """Playlist baseline (chỉ theo gu, α = 1) cạnh playlist MixNext (α và loại mix đang chọn), mỗi playlist là chuỗi
        tham lam length bài (#18) nối tiếp phiên hiện tại; step 0 là bài đang phát. Cột playlist, step, thông tin bài,
        explanation."""
        return self.compare_tracks(session.tracks, alpha, mix, length)

    def compare_tracks(self, tracks: Sequence[str], alpha: float, mix: str = RULE, length: int = CHAIN_LENGTH) -> pd.DataFrame:
        """Như compare, nhận thẳng các bài của phiên (để app nhớ kết quả theo bộ bài)."""
        scorer = self._mix(mix)
        parts = []
        for name, a in ((BASELINE, 1.0), (MIXNEXT, alpha)):
            chain = generate_chains(self._taste, [list(tracks)], scorer, a, length=length)[0]
            parts.append(self._chain_table(chain).assign(playlist=name))
        return pd.concat(parts, ignore_index=True)

    def compare_smoothness(self, compare: pd.DataFrame) -> dict[str, Smoothness]:
        """Chỉ số độ mượt (#13) của từng playlist trong bảng compare: các cặp liền kề, kể cả bài đang phát → bài 1."""
        return {name: smoothness([rows.sort_values("step")["track_id"].tolist()], self._features)
                for name, rows in compare.groupby("playlist", sort=False)}

    def transition_audio(self, current_id: str, next_id: str) -> bytes:
        """WAV nghe thử chuyển từ bài current_id sang next_id: đoạn tổng hợp của mỗi bài (nhịp trống theo BPM, hợp âm
        theo tông Camelot, độ to theo năng lượng), crossfade đoạn cuối bài này sang đoạn đầu bài kế."""
        clips = [synth_clip(float(t["bpm"]), str(t["camelot"]), float(t["energy"])) for t in map(self.track, (current_id, next_id))]
        return transition_wav(clips[0], clips[1], SR)

    def history(self, session: Session) -> pd.DataFrame:
        """Mọi bài của phiên theo thứ tự (seed rồi các bài đã chọn), kèm giải thích bước chuyển từ bài trước."""
        source = ["seed"] * session.n_seed + ["chọn"] * len(session.chosen)
        return self._chain_table(list(session.tracks)).assign(source=source)


class SampleDeck:
    """Bài mẫu thật (src/audio/clips.py) cho nghe thử: crossfade hai bài kèm điểm mix theo luật (cùng trọng số với app)
    và dòng giải thích của cặp đó. id bài là chuỗi như mọi id bài trong app. Không có bài mẫu thì ids rỗng."""

    def __init__(self, samples: pd.DataFrame, weights: MixWeights):
        self._samples = samples.assign(track_id=samples["track_id"].astype(str)).set_index("track_id", drop=False)
        tracks = self._samples[["track_id", "bpm", "camelot", "energy"]].reset_index(drop=True)
        self._rule = RuleMix(tracks, weights) if len(tracks) else None

    @classmethod
    def from_dir(cls, folder: str | Path | None, weights: MixWeights) -> SampleDeck:
        """Đọc thư mục bài mẫu (samples.json và WAV); folder None hoặc không có samples.json thì bộ rỗng."""
        return cls(load_samples(folder), weights)

    @property
    def ids(self) -> list[str]:
        return list(self._samples["track_id"])

    def label(self, track_id: str) -> str:
        row = self._samples.loc[track_id]
        return f"{row['title']} · {row['artist']}"

    def credit(self, track_id: str) -> str:
        """Ghi công theo giấy phép (markdown): tên bài kèm link trang bài, nghệ sĩ, giấy phép kèm link văn bản giấy phép."""
        row = self._samples.loc[track_id]
        return f"[{row['title']}]({row['url']}) · {row['artist']} ([{row['license']}]({row['license_url']}))"

    def score(self, a: str, b: str) -> float:
        """Điểm mix theo luật của cặp a → b."""
        return float(self._rule(a, [b])[0])

    @functools.cached_property
    def _best_pair(self) -> tuple[str, str]:
        pairs = [(a, b) for a in self.ids for b in self.ids if a != b]
        return max(pairs, key=lambda ab: self.score(*ab))

    def best_pair(self) -> tuple[str, str]:
        """Cặp (a, b) khác nhau có điểm mix theo luật cao nhất: cặp chọn sẵn khi mở app (cần ít nhất 2 bài mẫu);
        tính một lần cho mỗi bộ bài mẫu."""
        return self._best_pair

    def pair(self, a: str, b: str) -> tuple[bytes, float, str]:
        """(WAV crossfade a → b, điểm mix theo luật của cặp, dòng giải thích)."""
        first, second = self._samples.loc[a], self._samples.loc[b]
        return transition_wav(first["audio"], second["audio"], SR), self.score(a, b), explain(first, second)
