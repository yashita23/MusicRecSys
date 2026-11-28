"""Bảng kết quả chính trên test, 3 lần chạy (ticket #26, spec §7)."""
import pandas as pd
import pytest

from src.eval.main_table import CONFIGS, summarize


def test_configs_follow_the_rows_of_the_main_table_in_spec_7():
    assert CONFIGS == ("popularity", "itemknn", "als", "item2vec", "sasrec", "als+rule", "als+learned")


def test_summarize_gives_mean_and_sample_std_over_runs_in_spec_order():
    # ALS: NDCG 0,09; 0,10; 0,11 → trung bình 0,10, độ lệch chuẩn mẫu (ddof = 1) 0,01. Popularity tất định: std 0.
    runs = pd.DataFrame([
        {"config": "als", "run": 0, "ndcg": 0.09, "mixable_pct": 5.0},
        {"config": "popularity", "run": 0, "ndcg": 0.004, "mixable_pct": 3.0},
        {"config": "als", "run": 1, "ndcg": 0.10, "mixable_pct": 6.0},
        {"config": "popularity", "run": 1, "ndcg": 0.004, "mixable_pct": 3.0},
        {"config": "als", "run": 2, "ndcg": 0.11, "mixable_pct": 10.0},
        {"config": "popularity", "run": 2, "ndcg": 0.004, "mixable_pct": 3.0},
    ])
    table = summarize(runs)
    assert list(table["config"]) == ["popularity", "als"]  # theo thứ tự CONFIGS, chỉ các cấu hình có trong bảng
    als = table.set_index("config").loc["als"]
    assert als["n_runs"] == 3
    assert (als["ndcg_mean"], als["ndcg_std"]) == pytest.approx((0.10, 0.01))
    assert (als["mixable_pct_mean"], als["mixable_pct_std"]) == pytest.approx((7.0, 2.6457513))  # √((4 + 1 + 9) / 2)
    assert table.set_index("config").loc["popularity", "ndcg_std"] == 0.0


@pytest.fixture(scope="module")
def fake():
    from src.data.fake import make_fake_dataset

    return make_fake_dataset(n_sessions=200, n_tracks=400, random_seed=4)


@pytest.mark.parametrize("weights, alpha", [(None, 1.0), ((0.4, 0.4, 0.2), 0.6), ((0.0, 1.0, 0.0), 0.0)])
def test_one_configuration_scores_test_like_reranking_then_evaluating_and_generating_chains(fake, weights, alpha):
    from dataclasses import asdict

    from src.eval.main_table import evaluate_config
    from src.eval.run import evaluate
    from src.eval.smoothness import smoothness
    from src.eval.sweep import smoothness_seeds
    from src.models.base import export_candidates
    from src.models.item_knn import ItemKNN
    from src.rerank.combine import rerank_candidates
    from src.rerank.generate import generate_chains
    from src.rerank.mix_rule import MixWeights, RuleMix

    model = ItemKNN().fit(fake.sessions)
    rule = RuleMix(fake.tracks)
    mix = None if weights is None else rule.with_weights(MixWeights(*weights))
    row = evaluate_config(model, fake.tracks, fake.eval_targets, mix, alpha, n_smooth=12, random_seed=3)

    # Chuẩn: đường đi của #19 trên test (cả split), độ mượt trên 12 phiên test cố định
    test = fake.eval_targets[fake.eval_targets["split"] == "test"]
    ranked = export_candidates(model, test, "test")
    if mix is not None:
        ranked = rerank_candidates(ranked, test, mix, alpha, k=None)
    acc = evaluate(ranked, fake.eval_targets)
    seeds = smoothness_seeds(fake.eval_targets, 12, 3, split="test")
    assert seeds != smoothness_seeds(fake.eval_targets, 12, 3)  # mẫu test, không phải mẫu val mặc định
    smooth = asdict(smoothness(generate_chains(model, seeds, mix or rule.with_weights(MixWeights(0, 0, 0)), alpha), rule.features))
    assert {k: row[k] for k in ("hit_rate", "ndcg", "mrr", "n_sessions")} == pytest.approx(
        {"hit_rate": acc.hit_rate, "ndcg": acc.ndcg, "mrr": acc.mrr, "n_sessions": acc.n_sessions})
    assert {k: row[k] for k in smooth} == pytest.approx(smooth)
    assert row["alpha"] == alpha


def write_inputs(fake, root, mix_source="grid search #25: als, 2000 phiên val, random_seed 42 (grid.csv)"):
    """Bố cục như Kaggle Input: dữ liệu đã chia, params của ALS và item2vec (nhỏ cho dữ liệu giả), output #25."""
    import json

    from src.data.fake import write_fake
    from src.export_artifacts import MixParams
    from src.rerank.mix_rule import MixWeights

    write_fake(fake, root / "splited")
    (root / "als").mkdir(parents=True)
    (root / "als" / "als_params.json").write_text(json.dumps(
        {"params": {"factors": 4, "regularization": 0.1, "decay": 0.5}, "grid": [{"ndcg": 0.05}]}), encoding="utf-8")
    (root / "item2vec").mkdir()
    (root / "item2vec" / "item2vec_params.json").write_text(json.dumps(
        {"params": {"window": 3, "vector_size": 8, "epochs": 2, "ns_exponent": -0.5, "normalize": False, "decay": 0.5},
         "grid": [{"ndcg": 0.03}]}), encoding="utf-8")
    (root / "grid").mkdir()
    params = MixParams(MixWeights(0.4, 0.4, 0.2), 0.6, 0.2, source=mix_source)
    (root / "grid" / "mix_params.json").write_text(json.dumps(params.to_json(), ensure_ascii=False), encoding="utf-8")
    grid = pd.DataFrame([
        {"mix": "rule", "w_bpm": 0.4, "w_key": 0.4, "w_energy": 0.2, "alpha": a, "ndcg": 0.1 - 0.05 * (1 - a),
         "mixable_pct": 5 + 20 * (1 - a), "chosen": a == 0.6} for a in (0.0, 0.6, 1.0)
    ] + [
        {"mix": "learned", "w_bpm": None, "w_key": None, "w_energy": None, "alpha": a, "ndcg": 0.1 - 0.01 * (1 - a),
         "mixable_pct": 5 + 5 * (1 - a), "chosen": a == 0.2} for a in (0.0, 0.2, 1.0)
    ])
    grid.to_csv(root / "grid" / "grid.csv", index=False)


FAST = ["--n-smooth", "6", "--sasrec-max-epochs", "1", "--mix-max-epochs", "1"]


def test_cli_scores_every_configuration_for_each_run_then_writes_table_and_figure(fake, tmp_path):
    from src.eval.main_table import main

    write_inputs(fake, tmp_path / "input")
    out = tmp_path / "out"
    main(["--input", str(tmp_path / "input"), "--out", str(out), "--runs", "0", "1", *FAST])
    runs = pd.read_csv(out / "main_runs.csv")
    assert sorted(zip(runs["config"], runs["run"])) == sorted((c, r) for c in CONFIGS for r in (0, 1))
    by = runs.set_index(["config", "run"])
    assert by.loc[("als+rule", 0), "alpha"] == 0.6 and by.loc[("als+learned", 1), "alpha"] == 0.2
    assert (runs.loc[~runs["config"].str.contains("+", regex=False), "alpha"] == 1.0).all()  # chỉ theo gu
    assert (runs["n_pairs"] == 6 * 10).all()
    # Popularity và item-kNN liền kề tất định: hai lần chạy cho cùng kết quả
    assert by.loc[("itemknn", 0), "ndcg"] == by.loc[("itemknn", 1), "ndcg"]

    table = pd.read_csv(out / "main_table.csv")
    assert list(table["config"]) == list(CONFIGS) and (table["n_runs"] == 2).all()
    assert (out / "fig_tradeoff.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_cli_resumes_by_skipping_configurations_already_scored_with_the_same_settings(fake, tmp_path):
    from src.eval.main_table import main

    write_inputs(fake, tmp_path / "input")
    out = tmp_path / "out"
    args = ["--input", str(tmp_path / "input"), "--out", str(out), "--runs", "0", *FAST]
    main(args)
    runs = pd.read_csv(out / "main_runs.csv")
    runs["ndcg"] = -1.0  # đánh dấu: chạy lại mà chấm lại thì dấu này mất
    runs.to_csv(out / "main_runs.csv", index=False)
    main(args)
    again = pd.read_csv(out / "main_runs.csv")
    assert len(again) == len(CONFIGS) and (again["ndcg"] == -1.0).all()


def test_cli_refuses_to_mix_results_scored_with_other_settings(fake, tmp_path):
    from src.eval.main_table import main

    # Bản thử nhanh (mẫu 6 phiên) đã ghi vào out: chạy với mẫu khác không được trộn vào cùng bảng
    write_inputs(fake, tmp_path / "input")
    out = tmp_path / "out"
    main(["--input", str(tmp_path / "input"), "--out", str(out), "--runs", "0", *FAST])
    other = [a if a != "6" else "8" for a in FAST]
    with pytest.raises(SystemExit):
        main(["--input", str(tmp_path / "input"), "--out", str(out), "--runs", "1", *other])
    assert set(pd.read_csv(out / "main_runs.csv")["run"]) == {0}


@pytest.mark.parametrize("source", [
    "mặc định: trọng số của #12, α của #19 (reports/sweep_v1.csv)",       # chưa chạy grid search
    "grid search #25: item2vec, 2000 phiên val, random_seed 42 (grid.csv)",  # chọn trên mô hình gu khác ALS
])
def test_refuses_to_score_test_before_the_configuration_is_chosen_on_val_for_als(fake, tmp_path, source):
    from src.eval.main_table import main

    # Issue #26: chỉ đánh giá trên test một lần, sau khi đã chốt cấu hình (mix_params.json do grid search #25 ghi)
    write_inputs(fake, tmp_path / "input", mix_source=source)
    with pytest.raises(SystemExit):
        main(["--input", str(tmp_path / "input"), "--out", str(tmp_path / "out"), *FAST])
    assert not (tmp_path / "out" / "main_runs.csv").exists()


def test_refuses_to_run_without_the_grid_table_needed_for_the_final_figure(fake, tmp_path):
    from src.eval.main_table import main

    write_inputs(fake, tmp_path / "input")
    (tmp_path / "input" / "grid" / "grid.csv").unlink()
    with pytest.raises(SystemExit):
        main(["--input", str(tmp_path / "input"), "--out", str(tmp_path / "out"), *FAST])
    assert not (tmp_path / "out" / "main_runs.csv").exists()


def test_a_single_run_has_no_standard_deviation():
    # Thiếu lần chạy không được trông như kết quả tất định (std 0)
    table = summarize(pd.DataFrame([{"config": "als", "run": 0, "ndcg": 0.09}]))
    assert table.loc[0, "n_runs"] == 1 and pd.isna(table.loc[0, "ndcg_std"])
