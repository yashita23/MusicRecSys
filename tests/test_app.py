"""App MixNext (Demo v1, #21): logic phiên trong app/player.py, config, và giao diện qua AppTest."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tomllib", reason="app cần Python 3.11+ (đọc config bằng tomllib)")

from app.config import load_config  # noqa: E402
from app.player import Player  # noqa: E402
from src.data.fake import make_fake_dataset  # noqa: E402
from src.export_artifacts import build_artifacts, demo_playlists, write_artifacts  # noqa: E402
from src.rerank.explain import explain  # noqa: E402

DECAY = 0.7


@pytest.fixture(scope="module")
def artifacts():
    fake = make_fake_dataset(n_sessions=200, n_tracks=400, random_seed=7)
    vectors, index = fake.embeddings["fake"]
    demo = demo_playlists(fake.eval_targets, n=10)
    return build_artifacts(fake.tracks, vectors, index["track_id"], model="fake", decay=DECAY, demo=demo)


@pytest.fixture
def player(artifacts):
    return Player(artifacts)


def first_playlist(player):
    return player.start(player.playlists[0])


def test_a_session_starts_from_the_seed_with_the_last_seed_track_playing(player, artifacts):
    session = first_playlist(player)
    seed = artifacts.demo.set_index("session_id").loc[player.playlists[0], "seed_track_ids"]
    assert list(session.tracks) == list(seed) and session.chosen == ()
    assert player.now_playing(session)["track_id"] == seed[-1]
    history = player.history(session)
    assert history["track_id"].tolist() == list(seed) and (history["source"] == "seed").all()


def test_the_queue_has_ten_tracks_outside_the_session_with_scores_and_explanations(player):
    session = first_playlist(player)
    queue = player.queue(session, alpha=0.7)
    assert len(queue) == 10 and not set(queue["track_id"]) & set(session.tracks)
    assert (np.diff(queue["final"]) <= 0).all()
    playing = player.now_playing(session)
    assert queue["explanation"].tolist() == [explain(playing, row) for _, row in queue.iterrows()]


def test_choosing_a_queued_track_appends_it_plays_it_and_recomputes_the_queue(player):
    start = first_playlist(player)
    before = player.queue(start, alpha=0.7)
    pick = before["track_id"].iloc[3]
    after = player.choose(start, pick, alpha=0.7)

    assert after.tracks == start.tracks + (pick,) and after.chosen == (pick,)
    assert player.now_playing(after)["track_id"] == pick
    history = player.history(after)
    assert history["track_id"].iloc[-1] == pick and history["source"].iloc[-1] == "chọn"
    assert history["explanation"].iloc[-1] == explain(player.now_playing(start), player.now_playing(after))
    queue = player.queue(after, alpha=0.7)
    assert not set(queue["track_id"]) & set(after.tracks)  # seed và bài đã chọn không quay lại
    assert queue["track_id"].tolist() != before["track_id"].tolist()


def test_only_a_track_from_the_current_queue_can_be_chosen(player):
    session = first_playlist(player)
    outside = sorted(set(player.tracks_with_vectors) - set(player.queue(session, alpha=0.7)["track_id"]) - set(session.tracks))[0]
    with pytest.raises(ValueError, match="hàng đợi"):
        player.choose(session, outside, alpha=0.7)


def test_back_undoes_the_last_choice_and_restart_returns_to_the_seed(player):
    start = first_playlist(player)
    one = player.choose(start, player.queue(start, 0.7)["track_id"].iloc[0], 0.7)
    two = player.choose(one, player.queue(one, 0.7)["track_id"].iloc[0], 0.7)
    assert player.back(two) == one and player.back(one) == start
    assert player.back(start) == start  # đang ở seed: không lùi được nữa
    assert player.restart(two) == start


def test_alpha_only_reorders_the_same_candidates(player):
    session = first_playlist(player)
    by_taste, by_mix = player.queue(session, alpha=1.0, k=None), player.queue(session, alpha=0.0, k=None)
    assert set(by_taste["track_id"]) == set(by_mix["track_id"]) and len(by_taste) == 100
    assert by_taste["track_id"].tolist() != by_mix["track_id"].tolist()


def test_choosing_and_moving_alpha_take_under_a_second_on_a_full_size_catalog(artifacts):
    # Danh mục cỡ artifacts thật: khoảng 130 nghìn bài, vector 256 chiều
    rng = np.random.default_rng(0)
    n, dim = 130_000, 256
    ids = [f"{i:022d}" for i in range(n)]
    big_tracks = pd.DataFrame({
        "track_id": ids, "track_name": "x", "artist_name": "y", "tempo": 120.0, "bpm": rng.uniform(70, 180, n),
        "key": 0, "mode": 1, "camelot": rng.choice(["8A", "9A", "3B"], n), "energy": rng.uniform(0, 1, n), "n_occurrences": 1,
    })
    demo = pd.DataFrame({"session_id": [1], "seed_track_ids": [ids[:5]], "target_track_id": [ids[5]]})
    big = build_artifacts(big_tracks, rng.normal(size=(n, dim)).astype(np.float32), ids, "big", DECAY, demo)
    player = Player(big)
    session = player.start(1)
    player.queue(session, 0.7)  # lần đầu: tính ứng viên
    t = time.perf_counter()
    player.queue(session, 0.3)
    assert time.perf_counter() - t < 1.0  # kéo α
    t = time.perf_counter()
    after = player.choose(session, player.queue(session, 0.3)["track_id"].iloc[0], 0.3)
    player.queue(after, 0.3)
    player.history(after)
    assert time.perf_counter() - t < 1.0  # chọn bài: phiên, lịch sử, hàng đợi mới


def tid(name: str) -> str:
    return name.ljust(22, "x")


def test_a_hand_built_catalog_gives_the_expected_queue_and_explanation():
    # Seed S0..S4 cùng vector (1, 0); decay 0,7 → vector phiên 2,7731·(1, 0). Điểm gu = tích vô hướng:
    # P (1, 0) → 2,77; Q (0,5; 0) → 1,39; R (0, 1) → 0; 100 bài lấp chỗ (0, −1) → −2,77.
    # Bài đang phát S4: 8A, 124 BPM, năng lượng 0,7. Điểm mix theo luật (0,4·BPM + 0,4·tông + 0,2·năng lượng):
    # P (3B, 90, 0,1) → 0,08; Q (8A, 126, 0,68) → 0,996; R (9A, 124, 0,7) → 0,92; bài lấp như P → 0,08.
    seed = [tid(f"S{i}") for i in range(5)]
    P, Q, R = tid("P"), tid("Q"), tid("R")
    fillers = [tid(f"F{i:03d}") for i in range(100)]
    rows = [(t, "1A", 100.0, 0.5) for t in seed[:-1]] + [(seed[-1], "8A", 124.0, 0.7), (P, "3B", 90.0, 0.1), (Q, "8A", 126.0, 0.68), (R, "9A", 124.0, 0.7)]
    rows += [(t, "3B", 90.0, 0.1) for t in fillers]
    tracks = pd.DataFrame({
        "track_id": [r[0] for r in rows], "track_name": [r[0][:3] for r in rows], "artist_name": "x", "tempo": [r[2] for r in rows],
        "bpm": [r[2] for r in rows], "key": 0, "mode": 1, "camelot": [r[1] for r in rows], "energy": [r[3] for r in rows], "n_occurrences": 1,
    })
    ids = seed + [P, Q, R] + fillers
    vectors = np.array([[1, 0]] * 5 + [[1, 0], [0.5, 0], [0, 1]] + [[0, -1]] * 100, dtype=np.float32)
    demo = pd.DataFrame({"session_id": [1], "seed_track_ids": [seed], "target_track_id": [Q]})
    player = Player(build_artifacts(tracks, vectors, ids, "hand", DECAY, demo))
    session = player.start(1)

    assert player.queue(session, alpha=1.0)["track_id"].tolist()[:3] == [P, Q, R]
    by_mix = player.queue(session, alpha=0.0)
    assert by_mix["track_id"].tolist()[:2] == [Q, R]
    assert by_mix["mix"].tolist()[:2] == pytest.approx([0.996, 0.92])
    assert by_mix["explanation"].iloc[0] == "cùng tông 8A · BPM 124→126 · năng lượng 0,70→0,68"


def test_a_session_from_other_artifacts_is_not_valid_and_restarts(player, artifacts):
    session = first_playlist(player)
    assert player.is_valid(session)
    stranger = type(session)(session.playlist_id, ("z" * 22,) * 5, 5)
    assert not player.is_valid(stranger)
    assert not player.is_valid(type(session)(-1, session.tracks, session.n_seed))


def test_the_config_points_at_one_artifacts_folder_relative_to_the_config_file(tmp_path, monkeypatch):
    cfg_path = tmp_path / "app" / "config.toml"
    cfg_path.parent.mkdir()
    cfg_path.write_text("[data]\nartifacts = '../artifacts'\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    cfg = load_config(cfg_path)
    assert cfg.artifacts == (tmp_path / "artifacts").resolve()
    assert {p.name for p in cfg.missing_files()} >= {"manifest.json", "tracks.parquet"}


def test_a_missing_data_path_names_the_key_and_the_config_file(tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[data]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="artifacts") as err:
        load_config(cfg_path)
    assert "config.toml" in str(err.value)


def test_player_reads_an_artifacts_folder(artifacts, tmp_path):
    write_artifacts(artifacts, tmp_path)
    player = Player.from_dir(tmp_path)
    assert player.playlists == sorted(artifacts.demo["session_id"].tolist())
    assert player.default_alpha_for("rule") == artifacts.mix_params.rule_alpha


APP = Path(__file__).resolve().parents[1] / "app" / "main.py"


@pytest.fixture
def app_config(artifacts, tmp_path, monkeypatch):
    """artifacts/ giả ghi ra thư mục tạm, kèm config trỏ tới; app đọc config qua MIXNEXT_CONFIG."""
    write_artifacts(artifacts, tmp_path / "artifacts")
    cfg_path = tmp_path / "app" / "config.toml"
    cfg_path.parent.mkdir()
    cfg_path.write_text("[data]\nartifacts = '../artifacts'\n", encoding="utf-8")
    monkeypatch.setenv("MIXNEXT_CONFIG", str(cfg_path))
    return tmp_path


def run_app():
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    at = streamlit_testing.AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def queue_ids(at) -> list[str]:
    return [b.key.removeprefix("choose_") for b in at.button if b.key and b.key.startswith("choose_")]


def test_choosing_from_the_queue_updates_now_playing_history_and_queue(app_config):
    at = run_app()
    first = queue_ids(at)
    assert len(first) == 10
    at.button(key=f"choose_{first[2]}").click().run()
    assert not at.exception
    assert at.session_state["session"].current == first[2]
    assert first[2] not in queue_ids(at) and len(queue_ids(at)) == 10
    assert any(first[2] in str(df.value["track_id"].tolist()) for df in at.dataframe)  # bảng lịch sử có bài vừa chọn

    at.button(key="back").click().run()
    assert at.session_state["session"].chosen == ()
    at.button(key=f"choose_{first[0]}").click().run()
    at.button(key="restart").click().run()
    assert at.session_state["session"].chosen == () and queue_ids(at) == first


def test_moving_alpha_reorders_the_queue(app_config):
    at = run_app()
    before = queue_ids(at)
    at.slider(key="alpha").set_value(0.0).run()
    assert not at.exception and queue_ids(at) != before


def test_missing_artifacts_explain_how_to_build_them(app_config):
    (app_config / "artifacts" / "manifest.json").unlink()
    at = run_app()
    assert "python -m src.export_artifacts" in at.error[0].value


def test_a_broken_config_shows_an_error_instead_of_a_traceback(tmp_path, monkeypatch):
    monkeypatch.setenv("MIXNEXT_CONFIG", str(tmp_path / "missing.toml"))
    at = run_app()
    assert "missing.toml" in at.error[0].value


def test_the_app_picks_up_regenerated_artifacts_without_a_restart(app_config):
    from src.export_artifacts import fake_artifacts

    at = run_app()
    at.button(key=f"choose_{queue_ids(at)[0]}").click().run()
    fake_artifacts(app_config / "artifacts", n_demo=5, random_seed=99)  # danh mục khác hẳn, phiên cũ không còn hợp lệ
    at.run()
    assert not at.exception
    assert at.session_state["session"].chosen == () and len(queue_ids(at)) == 10


# --- Demo v2 (#28) ---


@pytest.fixture(scope="module")
def artifacts_v2():
    """Artifacts có mix học và mix_params của #25 (luật α 0,6, mix học α 0,2)."""
    from src.export_artifacts import MixParams
    from src.rerank.mix_learned import FEATURE_NAMES, MixEncoders
    from src.rerank.mix_rule import MixWeights

    fake = make_fake_dataset(n_sessions=200, n_tracks=400, random_seed=7)
    vectors, index = fake.embeddings["fake"]
    w = np.random.default_rng(0).normal(size=(4, len(FEATURE_NAMES))).astype(np.float32)
    encoders = MixEncoders([(w, np.zeros(4, np.float32))], [(w[::-1].copy(), np.zeros(4, np.float32))], 0.1)
    params = MixParams(MixWeights(0.4, 0.4, 0.2), 0.6, 0.2, source="grid search #25: fake")
    return build_artifacts(fake.tracks, vectors, index["track_id"], model="fake", decay=DECAY,
                           demo=demo_playlists(fake.eval_targets, n=10), mix_params=params, mix_learned=encoders)


def test_the_player_offers_the_learned_mix_with_its_own_default_alpha(artifacts_v2):
    from src.rerank.combine import final_scores, gu_norm

    player = Player(artifacts_v2)
    assert player.mix_kinds == ["rule", "learned"]
    assert (player.default_alpha_for("rule"), player.default_alpha_for("learned")) == (0.6, 0.2)
    session = first_playlist(player)
    queue = player.queue(session, 0.2, mix="learned")
    # Chuẩn: xếp lại 100 ứng viên theo α · gu_norm + (1 − α) · điểm mix học, lấy 10 bài đầu
    ids, taste = artifacts_v2.taste_model().candidates(list(session.tracks))
    final = final_scores(gu_norm(taste), artifacts_v2.learned_mix()(session.current, ids), 0.2)
    expected = [ids[i] for i in np.argsort(-final, kind="stable")[:10]]
    assert queue["track_id"].tolist() == expected
    assert queue["track_id"].tolist() != player.queue(session, 0.2, mix="rule")["track_id"].tolist()


def test_without_learned_weights_only_the_rule_mix_is_offered(player):
    assert player.mix_kinds == ["rule"]
    with pytest.raises(ValueError, match="learned"):
        player.queue(first_playlist(player), 0.5, mix="learned")


def test_search_matches_track_or_artist_name_ignoring_case_most_played_first(artifacts):
    player = Player(artifacts)
    tracks = artifacts.tracks
    name = tracks.sort_values("n_occurrences").iloc[-1]["track_name"]
    hits = player.search(name.upper()[1:-1], limit=5)
    assert 0 < len(hits) <= 5
    needle = name.lower()[1:-1]
    assert all(needle in t.lower() or needle in a.lower() for t, a in zip(hits["track_name"], hits["artist_name"]))
    assert hits["n_occurrences"].is_monotonic_decreasing
    assert player.search("   ").empty and player.search("không-có-bài-nào-tên-thế-này").empty


def test_a_session_from_three_picked_tracks_queues_new_tracks_and_restarts_to_them(artifacts):
    player = Player(artifacts)
    picked = artifacts.tracks["track_id"].iloc[[5, 50, 120]].tolist()
    session = player.start_custom(picked)
    assert session.tracks == tuple(picked) and session.n_seed == 3 and session.playlist_id is None
    assert session.current == picked[-1] and player.is_valid(session)
    queue = player.queue(session, 0.6)
    assert len(queue) == 10 and not set(queue["track_id"]) & set(picked)
    chosen = player.choose(session, queue["track_id"].iloc[0], 0.6)
    assert player.restart(chosen) == session


@pytest.mark.parametrize("picked", [[0, 1], [0, 1, 2, 3], [0, 0, 1]])
def test_a_custom_session_needs_exactly_three_different_tracks(artifacts, picked):
    player = Player(artifacts)
    with pytest.raises(ValueError, match="3"):
        player.start_custom(artifacts.tracks["track_id"].iloc[picked].tolist())


@pytest.mark.parametrize("mix", ["rule", "learned"])
def test_compare_puts_the_taste_only_baseline_next_to_mixnext_from_the_current_session(artifacts_v2, mix):
    from src.rerank.generate import generate_chains

    player = Player(artifacts_v2)
    session = first_playlist(player)
    session = player.choose(session, player.queue(session, 0.6, mix=mix)["track_id"].iloc[1], 0.6, mix=mix)
    table = player.compare(session, 0.3, mix=mix, length=6)
    # Chuẩn: sinh tham lam (#18) từ cả phiên hiện tại; baseline ở α = 1, MixNext ở α và loại mix đang chọn
    taste = artifacts_v2.taste_model()
    scorer = artifacts_v2.rule_mix() if mix == "rule" else artifacts_v2.learned_mix()
    for name, alpha in (("baseline", 1.0), ("MixNext", 0.3)):
        rows = table[table["playlist"] == name].sort_values("step")
        assert rows["track_id"].tolist() == generate_chains(taste, [list(session.tracks)], scorer, alpha, length=6)[0]
        assert rows["step"].tolist() == list(range(7)) and rows["explanation"].iloc[0] == ""
        assert {"bpm", "energy", "camelot", "track_name"} <= set(rows.columns)
    smooth = player.compare_smoothness(table)
    assert set(smooth) == {"baseline", "MixNext"} and all(m.n_pairs == 6 for m in smooth.values())


@pytest.fixture
def app_config_v2(artifacts_v2, tmp_path, monkeypatch):
    write_artifacts(artifacts_v2, tmp_path / "artifacts")
    cfg_path = tmp_path / "app" / "config.toml"
    cfg_path.parent.mkdir()
    cfg_path.write_text("[data]\nartifacts = '../artifacts'\n", encoding="utf-8")
    monkeypatch.setenv("MIXNEXT_CONFIG", str(cfg_path))
    return tmp_path


def test_switching_to_the_learned_mix_moves_alpha_to_its_chosen_value_and_reorders(app_config_v2):
    at = run_app()
    assert at.slider(key="alpha").value == 0.6
    before = queue_ids(at)
    at.radio(key="mix").set_value("learned").run()
    assert not at.exception
    assert at.slider(key="alpha").value == 0.2 and queue_ids(at) != before
    at.radio(key="mix").set_value("rule").run()
    assert at.slider(key="alpha").value == 0.6


def test_cold_start_from_three_tracks_found_by_name(app_config_v2, artifacts_v2):
    at = run_app()
    at.radio(key="source").set_value("custom").run()
    assert not at.exception and not queue_ids(at)  # chưa chọn đủ 3 bài thì chưa có hàng đợi
    picked = artifacts_v2.tracks.sort_values("n_occurrences", ascending=False)["track_id"].head(3).tolist()
    names = artifacts_v2.tracks.set_index("track_id")["track_name"]
    for i, track_id in enumerate(picked):  # tìm từng bài theo tên rồi thêm vào; bài đã chọn vẫn giữ khi đổi từ khóa
        at.text_input(key="search").input(names[track_id]).run()
        assert at.button(key="start_custom").disabled  # chưa đủ 3 bài
        at.multiselect(key="picked").set_value(picked[: i + 1]).run()
    assert not at.button(key="start_custom").disabled
    at.button(key="start_custom").click().run()
    assert not at.exception
    session = at.session_state["session"]
    assert session.playlist_id is None and session.tracks == tuple(picked)
    assert len(queue_ids(at)) == 10 and not set(queue_ids(at)) & set(picked)


def test_the_compare_tab_shows_both_playlists_and_their_bpm_energy_chart(app_config_v2):
    at = run_app()
    charts = at.get("plotly_chart")
    assert len(charts) == 2  # vòng Camelot (tab Nghe) và biểu đồ BPM/năng lượng (tab So sánh)
    playlists = [df.value for df in at.dataframe if "playlist" in df.value.columns]
    assert {name for df in playlists for name in df["playlist"]} == {"baseline", "MixNext"}


def test_search_ignores_accents_like_typing_beyonce_without_the_e_acute():
    fake = make_fake_dataset(n_sessions=200, n_tracks=400, random_seed=7)
    tracks = fake.tracks.copy()
    tracks.loc[tracks.index[0], ["track_name", "artist_name"]] = ["Crazy In Love", "Beyoncé"]
    tracks.loc[tracks.index[1], ["track_name", "artist_name"]] = ["Đêm Trăng", "Mỹ Tâm"]
    vectors, index = fake.embeddings["fake"]
    player = Player(build_artifacts(tracks, vectors, index["track_id"], model="fake", decay=DECAY,
                                    demo=demo_playlists(fake.eval_targets, n=5)))
    assert player.search("beyonce")["artist_name"].tolist() == ["Beyoncé"]
    assert player.search("dem trang")["track_name"].tolist() == ["Đêm Trăng"]
    assert player.search("MỸ TÂM")["artist_name"].tolist() == ["Mỹ Tâm"]


def test_search_options_keep_earlier_picks_first_then_new_hits(artifacts):
    player = Player(artifacts)
    picked = artifacts.tracks["track_id"].iloc[[3, 7]].tolist()
    hits = player.search(artifacts.tracks["track_name"].iloc[11])["track_id"].tolist()
    options = player.search_options(artifacts.tracks["track_name"].iloc[11], [*picked, "không-có-bài-này"])
    assert options[:2] == picked and set(hits) <= set(options) and len(options) == len(set(options))
    assert "không-có-bài-này" not in options


def test_the_session_follows_the_chosen_input(artifacts):
    player = Player(artifacts)
    a, b = player.playlists[:2]
    session = player.session_for_playlist(None, a)
    assert session == player.start(a)
    moved = player.choose(session, player.queue(session, 0.5)["track_id"].iloc[0], 0.5)
    assert player.session_for_playlist(moved, a) == moved          # cùng playlist: giữ các bài đã chọn
    assert player.session_for_playlist(moved, b) == player.start(b)  # đổi playlist: bắt đầu playlist mới
    assert player.custom_session(moved) is None                    # vừa chuyển sang tự chọn: chưa có phiên
    custom = player.start_custom(artifacts.tracks["track_id"].iloc[[1, 2, 3]].tolist())
    assert player.custom_session(custom) == custom
    assert player.session_for_playlist(custom, a) == player.start(a)


def test_an_unavailable_mix_falls_back_to_the_rule(artifacts, artifacts_v2):
    assert Player(artifacts).resolve_mix("learned") == "rule" and Player(artifacts).resolve_mix(None) == "rule"
    assert Player(artifacts_v2).resolve_mix("learned") == "learned"
    assert Player(artifacts).has_own_alpha("learned") is False and Player(artifacts_v2).has_own_alpha("learned") is True


# --- Nghe thử chuyển bài (#34) ---


def write_samples(folder, specs):
    """Bài mẫu giả: WAV tổng hợp và samples.json theo định dạng của src/audio/samples.py."""
    import json

    from src.audio.crossfade import to_wav
    from src.audio.synth import SR, synth_clip

    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for tid, (bpm, camelot, energy) in specs.items():
        (folder / f"{tid:06d}.wav").write_bytes(to_wav(synth_clip(bpm, camelot, energy, seconds=12.0), SR))
        rows.append({"track_id": tid, "file": f"{tid:06d}.wav", "title": f"Bài {tid}", "artist": "Nghệ sĩ",
                     "genre": "Pop", "license": "Attribution 4.0 International (CC BY 4.0)",
                     "license_url": "https://creativecommons.org/licenses/by/4.0/",
                     "url": f"https://freemusicarchive.org/music/a/b/t{tid}", "source": "fma_small",
                     "bpm": bpm, "camelot": camelot, "energy": energy})
    (folder / "samples.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


def test_the_transition_preview_crossfades_the_playing_track_into_the_chosen_one(player):
    from src.audio.crossfade import HEAD_SECONDS, OVERLAP_SECONDS, TAIL_SECONDS, read_wav
    from src.audio.synth import SR

    session = first_playlist(player)
    queue = player.queue(session, 0.6)["track_id"].tolist()
    wav = player.transition_audio(session.current, queue[0])
    signal, sr = read_wav(wav)
    assert sr == SR and len(signal) == int((TAIL_SECONDS + HEAD_SECONDS - OVERLAP_SECONDS) * SR)
    features = ["bpm", "camelot", "energy"]
    other = next(t for t in queue[1:] if not player.track(t)[features].equals(player.track(queue[0])[features]))
    assert wav != player.transition_audio(session.current, other)  # bài kế khác đặc trưng thì nghe khác


def test_a_pair_of_real_samples_comes_with_its_rule_mix_score_and_explanation(tmp_path, artifacts):
    from app.player import SampleDeck
    from src.audio.crossfade import read_wav
    from src.rerank.mix_rule import RuleMix

    write_samples(tmp_path, {1: (124.0, "8A", 0.7), 2: (126.0, "8A", 0.6), 3: (90.0, "3B", 0.2)})
    deck = SampleDeck.from_dir(tmp_path, artifacts.mix_params.rule_weights)
    assert deck.ids == ["1", "2", "3"] and deck.label("2") == "Bài 2 · Nghệ sĩ"
    assert "https://freemusicarchive.org/music/a/b/t2" in deck.credit("2") and "creativecommons.org" in deck.credit("2")
    wav, score, explanation = deck.pair("1", "2")
    assert read_wav(wav)[1] == 22050
    tracks = pd.DataFrame({"track_id": ["1", "2", "3"], "bpm": [124.0, 126.0, 90.0], "camelot": ["8A", "8A", "3B"],
                           "energy": [0.7, 0.6, 0.2]})
    rule = RuleMix(tracks, artifacts.mix_params.rule_weights)
    assert score == pytest.approx(rule("1", ["2"])[0]) and deck.pair("1", "3")[1] == pytest.approx(rule("1", ["3"])[0])
    assert explanation.startswith("cùng tông 8A · BPM 124→126")
    assert SampleDeck.from_dir(tmp_path / "không-có", artifacts.mix_params.rule_weights).ids == []
    assert SampleDeck.from_dir(None, artifacts.mix_params.rule_weights).ids == []


def test_the_config_may_name_a_folder_of_real_samples(tmp_path):
    cfg_path = tmp_path / "app" / "config.toml"
    cfg_path.parent.mkdir()
    cfg_path.write_text("[data]\nartifacts = '../artifacts'\naudio_samples = 'audio_samples'\n", encoding="utf-8")
    assert load_config(cfg_path).audio_samples == (tmp_path / "app" / "audio_samples").resolve()
    cfg_path.write_text("[data]\nartifacts = '../artifacts'\n", encoding="utf-8")
    assert load_config(cfg_path).audio_samples is None  # không bắt buộc


def test_real_sample_pairs_live_in_their_own_tab_and_the_synthetic_preview_is_gone(app_config):
    cfg = app_config / "app" / "config.toml"
    cfg.write_text("[data]\nartifacts = '../artifacts'\naudio_samples = '../samples'\n", encoding="utf-8")
    write_samples(app_config / "samples", {1: (124.0, "8A", 0.7), 2: (126.0, "8A", 0.6)})
    at = run_app()
    assert [tab.label for tab in at.tabs] == ["Nghe", "So sánh", "Nghe thử chuyển bài"]
    assert len(at.get("audio")) == 1  # chỉ cặp bài mẫu thật; âm thanh tổng hợp đã bỏ khỏi giao diện
    assert not any(sb.key == "preview_next" for sb in at.selectbox)
    at.selectbox(key="sample_b").set_value(at.selectbox(key="sample_a").value).run()
    assert not at.exception and len(at.get("audio")) == 1


def test_without_real_samples_the_transition_tab_says_how_to_add_them(app_config):
    at = run_app()
    assert not at.exception and len(at.get("audio")) == 0
    assert any("python -m src.audio.samples" in c.value for c in at.caption)


# --- Trình phát Spotify ---


def spotify_src(at) -> str | None:
    frames = at.get("iframe")
    assert len(frames) <= 1, "chỉ có một khung phát"
    return frames[0].proto.src if frames else None


def test_spotify_embed_url_is_built_only_from_a_valid_track_id():
    from app.ui import spotify_embed_url

    assert spotify_embed_url("65KWSO41BTzyBEthvaMqGS") == "https://open.spotify.com/embed/track/65KWSO41BTzyBEthvaMqGS"
    for bad in ("", "abc", "65KWSO41BTzyBEthvaMqG/", "../../../../evil.com/x", "65KWSO41BTzyBEthvaMqGS?autoplay=1"):
        assert spotify_embed_url(bad) is None


def test_the_spotify_player_starts_on_the_playing_track_and_listen_loads_a_queued_track(app_config):
    at = run_app()
    playing = at.session_state["session"].current
    assert spotify_src(at).endswith(f"/embed/track/{playing}")

    queued = queue_ids(at)[3]
    at.button(key=f"listen_{queued}").click().run()
    assert not at.exception
    assert spotify_src(at).endswith(f"/embed/track/{queued}")
    assert at.session_state["session"].current == playing  # nghe thử không phải là chọn: phiên không đổi

    chosen = queue_ids(at)[0]
    at.button(key=f"choose_{chosen}").click().run()
    assert spotify_src(at).endswith(f"/embed/track/{chosen}")  # chọn bài thì khung phát theo bài đang phát mới


def test_a_track_from_the_session_history_can_be_played(app_config):
    at = run_app()
    seed_first = at.session_state["session"].tracks[0]
    at.selectbox(key="listen_history").set_value(seed_first).run()
    assert not at.exception and spotify_src(at).endswith(f"/embed/track/{seed_first}")


def test_the_spotify_player_can_be_turned_off_for_offline_demos(app_config):
    at = run_app()
    at.toggle(key="spotify").set_value(False).run()
    assert not at.exception and spotify_src(at) is None and len(queue_ids(at)) == 10


def test_the_sample_pair_shown_first_is_the_one_that_mixes_best(tmp_path, artifacts):
    from app.player import SampleDeck

    write_samples(tmp_path, {1: (90.0, "3B", 0.2), 2: (124.0, "8A", 0.7), 3: (126.0, "8A", 0.6)})
    assert SampleDeck.from_dir(tmp_path, artifacts.mix_params.rule_weights).best_pair() in {("2", "3"), ("3", "2")}


def test_the_app_runs_offline_without_loading_the_sample_preparation_code(app_config):
    # #34: app chạy không mạng; phần tải FMA, giải mã mp3 (soundfile), ước lượng BPM chỉ dùng khi chuẩn bị
    import subprocess
    import sys

    code = (
        "import sys\n"
        "from streamlit.testing.v1 import AppTest\n"
        f"at = AppTest.from_file({str(APP)!r}, default_timeout=60).run()\n"
        "assert not at.exception, at.exception\n"
        "print(sorted(m for m in ('src.audio.samples', 'src.audio.analyze', 'soundfile', 'torch') if m in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=APP.parents[1], timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "[]"
