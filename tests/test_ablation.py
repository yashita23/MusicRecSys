"""Ablation BPM, tông, năng lượng của điểm mix theo luật (ticket #27, spec §7 Ablation)."""
import pandas as pd
import pytest

from src.eval.ablation import ablated_weights
from src.rerank.mix_rule import MixWeights


def test_dropping_each_component_renormalises_the_remaining_weights():
    dropped = ablated_weights(MixWeights(0.4, 0.4, 0.2))
    assert list(dropped) == ["bpm", "key", "energy"]
    assert dropped["bpm"] == pytest.approx(MixWeights(0.0, 2 / 3, 1 / 3))
    assert dropped["key"] == pytest.approx(MixWeights(2 / 3, 0.0, 1 / 3))
    assert dropped["energy"] == pytest.approx(MixWeights(0.5, 0.5, 0.0))


def test_dropping_the_only_nonzero_component_is_an_error():
    with pytest.raises(ValueError, match="bpm"):
        ablated_weights(MixWeights(1.0, 0.0, 0.0))


def test_cli_scores_each_ablation_with_the_chosen_alpha_for_each_run_then_writes_the_table(write_inputs, tmp_path):
    from src.eval.ablation import main

    write_inputs(tmp_path / "input")  # cấu hình #25: w 0,4/0,4/0,2, α 0,6
    # ablation chỉ cần ALS và mix theo luật: không đòi item2vec_params.json, grid.csv
    (tmp_path / "input" / "item2vec" / "item2vec_params.json").unlink()
    (tmp_path / "input" / "grid" / "grid.csv").unlink()
    out = tmp_path / "out"
    main(["--input", str(tmp_path / "input"), "--out", str(out), "--runs", "0", "1", "--n-smooth", "6"])
    runs = pd.read_csv(out / "ablation_runs.csv")
    names = ["als", "als+rule", "als+rule-bpm", "als+rule-key", "als+rule-energy"]
    assert sorted(zip(runs["config"], runs["run"])) == sorted((c, r) for c in names for r in (0, 1))
    by = runs[runs["run"] == 0].set_index("config")
    assert by.loc["als", "alpha"] == 1.0 and pd.isna(by.loc["als", "w_bpm"])
    assert (by.loc[names[1:], "alpha"] == 0.6).all()  # giữ nguyên α của #25
    weights = by.loc[names[1:], ["w_bpm", "w_key", "w_energy"]].to_numpy()
    assert weights.ravel().tolist() == pytest.approx([0.4, 0.4, 0.2, 0, 2 / 3, 1 / 3, 2 / 3, 0, 1 / 3, 0.5, 0.5, 0])

    table = pd.read_csv(out / "ablation.csv")
    assert list(table["config"]) == names and (table["n_runs"] == 2).all()
    assert {"ndcg_mean", "ndcg_std", "mixable_pct_mean", "mixable_pct_std", "w_bpm"} <= set(table.columns)
