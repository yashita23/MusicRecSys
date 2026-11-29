"""Dữ liệu chung cho test bảng chính (#26) và ablation (#27)."""
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def fake():
    from src.data.fake import make_fake_dataset

    return make_fake_dataset(n_sessions=200, n_tracks=400, random_seed=4)


def _write_inputs(fake, root, mix_source="grid search #25: als, 2000 phiên val, random_seed 42 (grid.csv)"):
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


@pytest.fixture
def write_inputs(fake):
    """write_inputs(root, mix_source=...): ghi bố cục Kaggle Input của bảng chính và ablation vào root."""
    return lambda root, **kwargs: _write_inputs(fake, root, **kwargs)
