import copy
import json
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from models.esmm_model import ESMMModel
from models.model_builder import ModelBuilder
from tasks.evaluate import Evaluate
from utils.config.config_utils import get_cfg_from_file
from utils.esmm_postprocess import esmm_postprocess_inference


ESMM_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "esmm.yaml"


def _load_esmm_cfg():
    return get_cfg_from_file(str(ESMM_CONFIG_PATH), merge_default=False)


def _make_fast_model_cfg(cfg, sparse_feature_number=4096):
    model_cfg = copy.deepcopy(cfg.model)
    model_cfg["network"]["sparse_feature_number"] = sparse_feature_number
    return model_cfg


def _make_synthetic_batch(cfg, num_samples=64, seed=42, all_zero_clicks=False):
    rng = np.random.default_rng(seed)
    feature_cfg = cfg.model["feature"]
    max_len = int(feature_cfg.get("max_len", 20))
    vocab = 1024

    inputs = {}
    for name in feature_cfg.get("sparse_seq", []):
        seq = rng.integers(0, vocab, size=(num_samples, max_len), dtype=np.int64)
        inputs[name] = seq
    for name in feature_cfg.get("sparse", []):
        inputs[name] = rng.integers(0, vocab, size=(num_samples, 1), dtype=np.int64)
    for name in feature_cfg.get("dense", []):
        inputs[name] = rng.normal(size=(num_samples, 1)).astype(np.float32)

    ctr_key = cfg.model.get("ctr_label", "label")
    conv_key = cfg.model.get("conversion_label", "label_register")
    if all_zero_clicks:
        ctr = np.zeros((num_samples, 1), dtype=np.float32)
        conv = np.zeros((num_samples, 1), dtype=np.float32)
    else:
        ctr = (rng.random((num_samples, 1)) < 0.35).astype(np.float32)
        # Ensure at least a few clicks and conversions so AUC & cvr_aux_loss are well-defined
        ctr[:6, 0] = 1.0
        ctr[6:12, 0] = 0.0
        conv = ((rng.random((num_samples, 1)) < 0.4) * ctr).astype(np.float32)
        conv[:3, 0] = 1.0
        conv[3:6, 0] = 0.0

    labels = {
        ctr_key: ctr,
        conv_key: conv,
    }
    return inputs, labels


def _to_tf_dataset(inputs, labels, batch_size=16):
    # ESMMModel.train_step / test_step unpacks (inputs, labels, sample_weight)
    dummy_weights = np.ones((next(iter(labels.values())).shape[0], 1), dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices((inputs, labels, dummy_weights))
    return ds.batch(batch_size)


def test_esmm_config_is_valid_json_and_consistent():
    raw_text = ESMM_CONFIG_PATH.read_text(encoding="utf-8")
    parsed_json = json.loads(raw_text)
    cfg = _load_esmm_cfg()

    assert parsed_json == dict(cfg)
    assert cfg.model["type"] == "ESMMModel"
    assert cfg.model["feature"]["type"] == "ESMMFeatureOp"
    assert cfg.model["network"]["type"] == "ESMMNetwork"
    assert isinstance(cfg.model["network"]["l2_reg"], float)

    # Check feature count aligns with network.num_sparse_fields
    model_sparse_seq = cfg.model["feature"]["sparse_seq"]
    model_sparse = cfg.model["feature"]["sparse"]
    assert len(model_sparse_seq) + len(model_sparse) == cfg.model["network"]["num_sparse_fields"]

    # Check every model feature is declared in input.input_column
    input_seq_names = {col["name"] for col in cfg.input["input_column"]["sparse_seq"]}
    input_sparse_names = {col["name"] for col in cfg.input["input_column"]["sparse"]}
    assert set(model_sparse_seq).issubset(input_seq_names)
    assert set(model_sparse).issubset(input_sparse_names)


def test_esmm_model_build_from_exact_config():
    cfg = _load_esmm_cfg()
    model = ModelBuilder.build(cfg.model)

    assert isinstance(model, ESMMModel)
    assert model.is_predictable is True
    assert model.is_trainable is False
    assert model.ctr_label_name == "label"
    assert model.conversion_label_name == "label_register"
    assert model.ctcvr_label_name == "ctcvr"
    assert model.export_outputs == ["ctr_prob", "ctcvr_prob"]


def test_esmm_forward_pass_with_config_schema():
    cfg = _load_esmm_cfg()
    model = ModelBuilder.build(_make_fast_model_cfg(cfg))
    inputs, _ = _make_synthetic_batch(cfg, num_samples=16)

    outputs = model(inputs, training=False)

    assert {"ctr_prob", "cvr_prob", "ctcvr_prob", "ctr_logits", "cvr_logits"}.issubset(outputs.keys())
    for key in ("ctr_prob", "cvr_prob", "ctcvr_prob"):
        arr = outputs[key].numpy()
        assert arr.shape == (16, 1)
        assert np.all(np.isfinite(arr))
        assert np.all((arr >= 0.0) & (arr <= 1.0))

    np.testing.assert_allclose(
        outputs["ctcvr_prob"].numpy(),
        outputs["ctr_prob"].numpy() * outputs["cvr_prob"].numpy(),
        rtol=1e-5,
        atol=1e-6,
    )


def test_esmm_train_and_evaluate_with_config():
    cfg = _load_esmm_cfg()
    model = ModelBuilder.build(_make_fast_model_cfg(cfg))
    model.build_trainable_model()
    assert model.is_trainable is True

    train_x, train_y = _make_synthetic_batch(cfg, num_samples=64, seed=1)
    valid_x, valid_y = _make_synthetic_batch(cfg, num_samples=32, seed=2)
    train_ds = _to_tf_dataset(train_x, train_y, batch_size=16)
    valid_ds = _to_tf_dataset(valid_x, valid_y, batch_size=16)

    history = model.fit(train_ds, validation_data=valid_ds, epochs=2, verbose=0).history
    expected_metrics = {"loss", "ctr_loss", "ctcvr_loss", "cvr_aux_loss", "auc_ctr", "auc_ctcvr"}
    assert expected_metrics.issubset(history.keys())
    for metric_name in expected_metrics:
        assert np.all(np.isfinite(history[metric_name]))
        assert np.all(np.isfinite(history[f"val_{metric_name}"]))

    eval_result = model.evaluate(valid_ds, return_dict=True, verbose=0)
    assert expected_metrics.issubset(eval_result.keys())
    for metric_name in expected_metrics:
        assert np.isfinite(eval_result[metric_name])


def test_esmm_zero_click_batch_cvr_aux_loss_is_zero():
    cfg = _load_esmm_cfg()
    model = ModelBuilder.build(_make_fast_model_cfg(cfg))
    model.build_trainable_model()

    x, y = _make_synthetic_batch(cfg, num_samples=16, all_zero_clicks=True)
    ds = _to_tf_dataset(x, y, batch_size=16)

    eval_result = model.evaluate(ds, return_dict=True, verbose=0)
    assert float(eval_result["cvr_aux_loss"]) == pytest.approx(0.0, abs=1e-7)
    assert np.isfinite(eval_result["loss"])


def test_esmm_load_weights_before_build(tmp_path):
    cfg = _load_esmm_cfg()
    fast_cfg = _make_fast_model_cfg(cfg)
    inputs, _ = _make_synthetic_batch(cfg, num_samples=8, seed=7)

    model_a = ModelBuilder.build(fast_cfg)
    out_a = model_a(inputs, training=False)

    weights_path = tmp_path / "esmm.weights.h5"
    model_a.save_weights(str(weights_path))

    model_b = ModelBuilder.build(copy.deepcopy(fast_cfg))
    assert not model_b.built
    model_b.load_weights(str(weights_path))
    assert model_b.built

    out_b = model_b(inputs, training=False)
    for key in ("ctr_prob", "cvr_prob", "ctcvr_prob"):
        np.testing.assert_allclose(out_a[key].numpy(), out_b[key].numpy(), rtol=1e-6, atol=1e-6)


def test_esmm_postprocess_and_config_evaluators(tmp_path, monkeypatch):
    from utils.config import constants

    monkeypatch.setattr(constants, "LOCAL_OUTPUT_DIR", str(tmp_path))

    cfg = _load_esmm_cfg()
    model = ModelBuilder.build(_make_fast_model_cfg(cfg))
    inputs, labels = _make_synthetic_batch(cfg, num_samples=64, seed=11)
    outputs = model(inputs, training=False)

    y_true_dict = {k: v.reshape(-1) for k, v in labels.items()}
    # Simulate exported model containing only export_outputs (ctr_prob, ctcvr_prob)
    y_pred_dict = {
        "ctr_prob": outputs["ctr_prob"].numpy().reshape(-1),
        "ctcvr_prob": outputs["ctcvr_prob"].numpy().reshape(-1),
    }

    esmm_postprocess_inference(y_true_dict, y_pred_dict, cfg.predict)

    assert "ctcvr" in y_true_dict
    np.testing.assert_allclose(y_true_dict["ctcvr"], y_true_dict["label"] * y_true_dict["label_register"])
    assert "cvr_prob" in y_pred_dict
    np.testing.assert_allclose(
        y_pred_dict["cvr_prob"],
        outputs["cvr_prob"].numpy().reshape(-1),
        rtol=1e-5,
        atol=1e-5,
    )

    for eval_cfg in cfg.predict["evaluator"]:
        evaluator = Evaluate(eval_cfg, print_detail_log=False)
        metrics_res = evaluator.run(y_true_dict, y_pred_dict, group_columns={})
        assert metrics_res is not None

    assert (tmp_path / "monitor.csv").exists()


def test_sequence_attention_mask_strict_zero_for_padding():
    from networks.esmm_network import SequenceAttention

    attn = SequenceAttention(dim=8, num_heads=2, dropout=0.0)
    rng = np.random.default_rng(123)
    x = rng.normal(size=(2, 5, 8)).astype(np.float32)

    # Sample 0: first 2 positions valid, last 3 padded; Sample 1: all padded
    mask = np.array([[1, 1, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=np.float32)
    x_a = x.copy()
    x_b = x.copy()
    # Perturb padded positions heavily - valid outputs must remain identical
    x_b[0, 2:, :] = 999.0

    out_a = attn(tf.constant(x_a), mask=tf.constant(mask), training=False).numpy()
    out_b = attn(tf.constant(x_b), mask=tf.constant(mask), training=False).numpy()

    np.testing.assert_allclose(out_a[0, :2], out_b[0, :2], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_a[0, 2:], 0.0, atol=1e-7)
    np.testing.assert_allclose(out_a[1], 0.0, atol=1e-7)


def test_slot_target_attention_weights_and_empty_history():
    cfg = _load_esmm_cfg()
    model = ModelBuilder.build(_make_fast_model_cfg(cfg))
    inputs, _ = _make_synthetic_batch(cfg, num_samples=6, seed=21)

    seq_key = cfg.model["feature"]["click_slot_seq_name"]
    ts_key = cfg.model["feature"]["click_ts_seq_name"]
    # Sample 0: 3 valid slots + 17 zeros; Sample 1: completely empty history
    inputs[seq_key][0] = np.array([101, 102, 103] + [0] * 17, dtype=np.int64)
    inputs[ts_key][0] = np.array([11, 12, 13] + [0] * 17, dtype=np.int64)
    inputs[seq_key][1] = np.zeros(20, dtype=np.int64)
    inputs[ts_key][1] = np.zeros(20, dtype=np.int64)

    out = model.predict_with_attribution(inputs)
    assert "clk_slot_attn_weights" in out
    weights = out["clk_slot_attn_weights"].numpy()
    assert weights.shape == (6, 20)

    # Sample 0: weights sum to 1 over valid positions and 0 on padding
    assert float(np.sum(weights[0, :3])) == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_allclose(weights[0, 3:], 0.0, atol=1e-7)
    # Sample 1: empty history -> exact zero weights everywhere
    np.testing.assert_allclose(weights[1], 0.0, atol=1e-7)


def test_esmm_touchpoint_dropout_and_ctcvr_only_label():
    cfg = _load_esmm_cfg()
    model_cfg = _make_fast_model_cfg(cfg)
    model_cfg["touchpoint_dropout_rate"] = 0.5
    model_cfg["empty_history_dropout_rate"] = 0.2
    model = ModelBuilder.build(model_cfg)
    model.build_trainable_model()

    inputs, labels = _make_synthetic_batch(cfg, num_samples=32, seed=9)
    seq_key = model.click_slot_seq_name
    ts_key = model.click_ts_seq_name
    # Ensure non-zero inputs so we can verify synchronized dropout
    inputs[seq_key] = np.where(inputs[seq_key] == 0, 7, inputs[seq_key])
    inputs[ts_key] = np.where(inputs[ts_key] == 0, 9, inputs[ts_key])

    # Inference mode must not alter inputs
    out_eval = model._apply_touchpoint_dropout(inputs, training=False)
    np.testing.assert_array_equal(out_eval[seq_key], inputs[seq_key])

    # Training mode must synchronously mask both slot_seq and ts_seq
    tf_inputs = {k: tf.constant(v) for k, v in inputs.items()}
    out_train = model._apply_touchpoint_dropout(tf_inputs, training=True)
    slot_zero = out_train[seq_key].numpy() == 0
    ts_zero = out_train[ts_key].numpy() == 0
    assert np.any(slot_zero)
    np.testing.assert_array_equal(slot_zero, ts_zero)

    # Verify training works when labels provide ctcvr directly without conversion_label
    ctcvr_only_labels = {
        "label": labels["label"],
        "ctcvr": labels["label"] * labels["label_register"],
    }
    ds = _to_tf_dataset(inputs, ctcvr_only_labels, batch_size=16)
    history = model.fit(ds, epochs=1, verbose=0).history
    assert np.all(np.isfinite(history["loss"]))
    assert np.all(np.isfinite(history["cvr_aux_loss"]))


def test_esmm_sample_level_counterfactual_loo_and_shapley():
    from utils.esmm_attribution_eval import ESMMCounterfactualEvaluator

    cfg = _load_esmm_cfg()
    model = ModelBuilder.build(_make_fast_model_cfg(cfg))
    inputs, labels = _make_synthetic_batch(cfg, num_samples=24, seed=31)

    # Use a compact set of slot IDs so multiple samples share slots
    seq_key = cfg.model["feature"]["click_slot_seq_name"]
    cur_key = cfg.model["feature"]["current_slot_name"]
    rng = np.random.default_rng(31)
    slot_pool = np.array([101, 102, 103, 104, 105], dtype=np.int64)
    inputs[cur_key] = rng.choice(slot_pool, size=(24, 1))
    hist = np.zeros((24, 20), dtype=np.int64)
    for i in range(24):
        k = int(rng.integers(1, 5))
        hist[i, :k] = rng.choice(slot_pool, size=k, replace=True)
    inputs[seq_key] = hist

    evaluator = ESMMCounterfactualEvaluator(model=model, inference_batch_size=32, seed=42)
    res = evaluator.evaluate_samples(inputs, labels=labels, modes=("loo", "shapley"), num_permutations=6)

    slot_df = res["slot_summary"]
    g = res["global_stats"]
    assert not slot_df.empty
    assert set(slot_df["slot_id"].tolist()).issubset({str(s) for s in slot_pool.tolist()})
    # Exact Shapley efficiency: sum(shapley_assist) == total_history_lift
    assert g["total_shapley_assist_ctcvr"] == pytest.approx(g["total_history_lift_ctcvr"], abs=1e-5)
    # Exact global conservation: sum(esmm_total_shapley) == total_baseline_ctcvr
    assert g["total_esmm_shapley"] == pytest.approx(g["total_baseline_ctcvr"], abs=1e-5)


def test_esmm_path_level_counterfactual_rollout_exact_shapley():
    from utils.esmm_attribution_eval import ESMMCounterfactualEvaluator

    cfg = _load_esmm_cfg()
    model = ModelBuilder.build(_make_fast_model_cfg(cfg))
    inputs, _ = _make_synthetic_batch(cfg, num_samples=9, seed=41)
    seq_key = cfg.model["feature"]["click_slot_seq_name"]
    cur_key = cfg.model["feature"]["current_slot_name"]

    # Construct 3 multi-touch paths (3 exposures each, slots 201 -> 202 -> 203)
    paths = []
    for p_idx in range(3):
        path = []
        history_so_far = []
        for step_idx, s_id in enumerate([201, 202, 203]):
            row_i = p_idx * 3 + step_idx
            step_dict = {k: v[row_i].copy() for k, v in inputs.items()}
            step_dict[cur_key] = np.array([s_id], dtype=np.int64)
            seq_arr = np.zeros(20, dtype=np.int64)
            for j, prev_s in enumerate(history_so_far):
                seq_arr[j] = prev_s
            step_dict[seq_key] = seq_arr
            path.append(step_dict)
            history_so_far.append(s_id)
        paths.append(path)

    evaluator = ESMMCounterfactualEvaluator(model=model, inference_batch_size=32, seed=42)
    res = evaluator.evaluate_paths(paths, modes=("loo", "shapley"), exact_shapley_max_slots=5)

    slot_df = res["slot_summary"]
    g = res["global_stats"]
    assert set(slot_df["slot_id"].tolist()) == {"201", "202", "203"}
    # Exact path-level Shapley efficiency: sum(path_shapley) == total_path_conversion_value
    assert g["total_path_shapley"] == pytest.approx(g["total_path_conversion_value"], abs=1e-5)


def test_esmm_counterfactual_task_and_shapley_comparison(tmp_path):
    from tasks.esmm_counterfactual import ESMMCounterfactualTask
    from tasks.pipeline import AdsRecPipeline
    from tasks.task_builder import TaskBuilder

    cfg = _load_esmm_cfg()
    cfg.model = _make_fast_model_cfg(cfg)

    inputs, labels = _make_synthetic_batch(cfg, num_samples=32, seed=55)
    seq_key = cfg.model["feature"]["click_slot_seq_name"]
    cur_key = cfg.model["feature"]["current_slot_name"]
    rng = np.random.default_rng(55)
    slot_pool = np.array([301, 302, 303, 304, 305, 306], dtype=np.int64)
    inputs[cur_key] = rng.choice(slot_pool, size=(32, 1))
    hist = np.zeros((32, 20), dtype=np.int64)
    for i in range(32):
        hist[i, :3] = rng.choice(slot_pool, size=3, replace=False)
    inputs[seq_key] = hist
    ds = _to_tf_dataset(inputs, labels, batch_size=16)

    # Write mock external attribution Shapley CSV
    attr_csv = tmp_path / "attribution_shapley.csv"
    attr_csv.write_text(
        "slot_id,shapley_value\n301,0.35\n302,0.25\n303,0.18\n304,0.12\n305,0.06\n306,0.04\n",
        encoding="utf-8",
    )

    cf_cfg = copy.deepcopy(cfg.esmm_counterfactual)
    cf_cfg["output_dir"] = str(tmp_path)
    cf_cfg["featuremap_path"] = ""
    cf_cfg["attribution_shapley_path"] = str(attr_csv)
    cf_cfg["max_batches"] = 2
    cf_cfg["num_permutations"] = 4
    cfg["esmm_counterfactual"] = cf_cfg

    # Verify TaskBuilder registration
    built_task = TaskBuilder.build(cf_cfg)
    assert isinstance(built_task, ESMMCounterfactualTask)

    # Run through AdsRecPipeline with pre-attached dataset
    pipe = AdsRecPipeline(cfg, ["esmm_counterfactual"])
    pipe.tasks[0].test_dataset = ds
    pipe.run()

    task = pipe.tasks[0]
    assert task.results is not None
    assert (tmp_path / "esmm_slot_counterfactual.csv").exists()
    assert (tmp_path / "esmm_counterfactual_report.json").exists()

    report = json.loads((tmp_path / "esmm_counterfactual_report.json").read_text(encoding="utf-8"))
    comp = report["comparison"]
    assert comp["aligned_slot_count"] == 6
    assert comp["coverage_vs_attribution"] == pytest.approx(1.0)
    assert "esmm_total_shapley" in comp["metrics_by_column"]
    assert "spearman" in comp["metrics_by_column"]["esmm_total_shapley"]
    assert "kendall_tau" in comp["metrics_by_column"]["esmm_total_shapley"]
    assert "share_mae" in comp["metrics_by_column"]["esmm_total_shapley"]


def test_esmm_recovers_assisting_slot_vs_placebo_slot():
    """End-to-end sanity check: ESMM trained with touchpoint dropout recovers
    higher counterfactual assisting delta for a true seed slot than a placebo slot."""
    from utils.esmm_attribution_eval import ESMMCounterfactualEvaluator

    cfg = _load_esmm_cfg()
    model_cfg = _make_fast_model_cfg(cfg, sparse_feature_number=1024)
    model_cfg["network"]["ctr_fc_sizes"] = [32, 16]
    model_cfg["network"]["cvr_fc_sizes"] = [32, 16]
    model_cfg["network"]["dropout_rate"] = 0.0
    model_cfg["network"]["embedding_dropout"] = 0.0
    model_cfg["network"]["l2_reg"] = 0.0
    model_cfg["optimizer"]["params"]["learning_rate"] = 0.01
    model_cfg["touchpoint_dropout_rate"] = 0.1
    model_cfg["empty_history_dropout_rate"] = 0.05
    model_cfg["loss_weight_mode"] = "fixed"
    model_cfg["cvr_aux_weight"] = 1.0

    model = ModelBuilder.build(model_cfg)
    model.build_trainable_model()

    n_samples = 256
    inputs, _ = _make_synthetic_batch(cfg, num_samples=n_samples, seed=77)
    seq_key = model.click_slot_seq_name
    ts_key = model.click_ts_seq_name
    cur_key = model_cfg["feature"]["current_slot_name"]

    # Zero out unrelated sparse noise so signal is cleanly identifiable in few epochs
    for k in model_cfg["feature"]["sparse_seq"]:
        inputs[k] = np.zeros_like(inputs[k])
    for k in model_cfg["feature"]["sparse"]:
        inputs[k] = np.ones_like(inputs[k])

    rng = np.random.default_rng(77)
    TRUE_ASSIST_SLOT = 501
    PLACEBO_SLOT = 502
    CLOSER_SLOT = 600

    inputs[cur_key] = np.full((n_samples, 1), CLOSER_SLOT, dtype=np.int64)
    has_assist = rng.random(n_samples) < 0.5
    has_placebo = rng.random(n_samples) < 0.5

    hist_slots = np.zeros((n_samples, 20), dtype=np.int64)
    hist_ts = np.zeros((n_samples, 20), dtype=np.int64)
    for i in range(n_samples):
        pos = 0
        if has_assist[i]:
            hist_slots[i, pos] = TRUE_ASSIST_SLOT
            hist_ts[i, pos] = 10
            pos += 1
        if has_placebo[i]:
            hist_slots[i, pos] = PLACEBO_SLOT
            hist_ts[i, pos] = 10

    inputs[seq_key] = hist_slots
    inputs[ts_key] = hist_ts

    # Ground truth: clicking CLOSER_SLOT converts with high prob ONLY if TRUE_ASSIST_SLOT was clicked before
    ctr = np.ones((n_samples, 1), dtype=np.float32)
    conv = np.where(has_assist, 1.0, 0.0).reshape(-1, 1).astype(np.float32)
    labels = {"label": ctr, "label_register": conv}

    ds = _to_tf_dataset(inputs, labels, batch_size=32)
    model.fit(ds, epochs=12, verbose=0)

    evaluator = ESMMCounterfactualEvaluator(model=model, inference_batch_size=128, seed=77)
    res = evaluator.evaluate_samples(inputs, labels=labels, modes=("loo", "shapley"), num_permutations=8)
    slot_df = res["slot_summary"].set_index("slot_id")

    assist_loo = float(slot_df.loc[str(TRUE_ASSIST_SLOT), "loo_delta_ctcvr"])
    placebo_loo = float(slot_df.loc[str(PLACEBO_SLOT), "loo_delta_ctcvr"])
    assist_shap = float(slot_df.loc[str(TRUE_ASSIST_SLOT), "shapley_assist_ctcvr"])
    placebo_shap = float(slot_df.loc[str(PLACEBO_SLOT), "shapley_assist_ctcvr"])

    assert assist_loo > placebo_loo + 10.0
    assert assist_shap > placebo_shap + 10.0


def test_esmm_counterfactual_featuremap_decoding_and_slot_output_format(tmp_path):
    """Verify FeatureMapDecoder maps encoded indices (even across separate slot_id vs
    click_slot_seq vocabularies) back to real slot_ids and outputs clean slot_id->value files."""
    import pandas as pd
    from tasks.pipeline import AdsRecPipeline
    from utils.esmm_attribution_eval import ESMMCounterfactualEvaluator

    cfg = _load_esmm_cfg()
    cfg.model = _make_fast_model_cfg(cfg)

    # Create a featureMap where slot_id and auid_hwdsp_clk_slotid_seq_time_365d have
    # DIFFERENT encoded indices for the SAME real slot_id values (plus unrelated noise keys)
    fmap_path = tmp_path / "featureMap.json"
    featuremap = {
        "slot_id,w53s4q15vd": 101,
        "slot_id,slot_feed_02": 102,
        "slot_id,slot_splash_03": 103,
        "auid_hwdsp_clk_slotid_seq_time_365d,w53s4q15vd": 801,
        "auid_hwdsp_clk_slotid_seq_time_365d,slot_feed_02": 802,
        "auid_hwdsp_clk_slotid_seq_time_365d,slot_splash_03": 803,
        "unrelated_feature,ignore_me": 999,
    }
    fmap_path.write_text(json.dumps(featuremap), encoding="utf-8")

    inputs, labels = _make_synthetic_batch(cfg, num_samples=18, seed=88)
    seq_key = cfg.model["feature"]["click_slot_seq_name"]
    cur_key = cfg.model["feature"]["current_slot_name"]
    # Current exposures use slot_id indices 101/102/103
    inputs[cur_key] = np.array([[101], [102], [103]] * 6, dtype=np.int64)
    # Historical click sequences use click_slot_seq indices 801/802/803
    hist = np.zeros((18, 20), dtype=np.int64)
    for i in range(18):
        hist[i, :2] = [801, 802] if i % 2 == 0 else [802, 803]
    inputs[seq_key] = hist
    ds = _to_tf_dataset(inputs, labels, batch_size=9)

    # External attribution Shapley keyed by REAL decoded slot_id strings
    attr_csv = tmp_path / "attr_shapley.csv"
    attr_csv.write_text(
        "slot_id,shapley_value\nw53s4q15vd,0.50\nslot_feed_02,0.30\nslot_splash_03,0.20\n",
        encoding="utf-8",
    )

    cf_cfg = copy.deepcopy(cfg.esmm_counterfactual)
    cf_cfg["output_dir"] = str(tmp_path)
    cf_cfg["featuremap_path"] = str(fmap_path)
    cf_cfg["attribution_shapley_path"] = str(attr_csv)
    cf_cfg["max_batches"] = 2
    cf_cfg["num_permutations"] = 4
    cfg["esmm_counterfactual"] = cf_cfg

    pipe = AdsRecPipeline(cfg, ["esmm_counterfactual"])
    pipe.tasks[0].test_dataset = ds
    pipe.run()

    # Check clean 2-column "slot_id -> output_value" CSV & JSON outputs
    out_csv = tmp_path / "esmm_slot_output.csv"
    out_json = tmp_path / "esmm_slot_output.json"
    assert out_csv.exists()
    assert out_json.exists()

    pair_df = pd.read_csv(out_csv)
    assert list(pair_df.columns) == ["slot_id", "output_value"]
    expected_real_slots = {"w53s4q15vd", "slot_feed_02", "slot_splash_03"}
    assert set(pair_df["slot_id"].tolist()) == expected_real_slots

    pair_map = json.loads(out_json.read_text(encoding="utf-8"))
    assert set(pair_map.keys()) == expected_real_slots

    # Verify direct credit (101/102/103) and assist credit (801/802/803) merged onto the same 3 real slots
    summary_df = pipe.tasks[0].results["slot_summary"]
    assert set(summary_df["slot_id"].tolist()) == expected_real_slots
    assert all(summary_df["imp_cnt"] == 6)
    assert all(summary_df["history_appear_cnt"] > 0)

    # Verify external real-slot Shapley alignment succeeded with 100% coverage
    report = json.loads((tmp_path / "esmm_counterfactual_report.json").read_text(encoding="utf-8"))
    assert report["global_stats"]["decoded_with_featuremap"] is True
    assert report["comparison"]["aligned_slot_count"] == 3
    assert report["comparison"]["coverage_vs_attribution"] == pytest.approx(1.0)

    # Also verify path-level rollout decodes & aligns across separate vocabularies
    path = []
    for step_idx, (cur_idx, hist_list) in enumerate([(101, []), (102, [801]), (103, [801, 802])]):
        st = {k: v[step_idx].copy() for k, v in inputs.items()}
        st[cur_key] = np.array([cur_idx], dtype=np.int64)
        s_arr = np.zeros(20, dtype=np.int64)
        for j, h in enumerate(hist_list):
            s_arr[j] = h
        st[seq_key] = s_arr
        path.append(st)

    evaluator = ESMMCounterfactualEvaluator(
        model=pipe.tasks[0].model,
        featuremap_path=str(fmap_path),
        inference_batch_size=16,
    )
    path_res = evaluator.evaluate_paths([path], modes=("loo", "shapley"))
    assert set(path_res["slot_outputs"].keys()) == expected_real_slots
    assert path_res["global_stats"]["total_path_shapley"] == pytest.approx(
        path_res["global_stats"]["total_path_conversion_value"], abs=1e-5
    )



def test_esmm_calibrate_executor_multi_head_and_repeat_valid(tmp_path, monkeypatch):
    """Verify CalibrateExecutor calibrates both cvr_prob & ctcvr_prob on ESMMModel
    without hanging when input.repeat_valid=True, and exports cleanly."""
    from tasks.calibrate import CalibrateExecutor
    from utils import global_variables as gv
    from utils.config import constants

    monkeypatch.setattr(constants, "LOCAL_OUTPUT_DIR", str(tmp_path))

    cfg = _load_esmm_cfg()
    cfg.model = _make_fast_model_cfg(cfg)
    cfg.train["validation_steps"] = 3
    monkeypatch.setattr(gv, "TOTAL_CONFIG", cfg)

    model = ModelBuilder.build(cfg.model)
    model.build_trainable_model()
    inputs, labels = _make_synthetic_batch(cfg, num_samples=64, seed=99)
    # Run one step so variables are built
    valid_ds = _to_tf_dataset(inputs, labels, batch_size=16)
    model.fit(valid_ds, epochs=1, verbose=0)

    # Simulate input.repeat_valid=True (infinite repeated valid_dataset)
    repeated_valid_ds = valid_ds.repeat()

    calib_cfg = copy.deepcopy(cfg.calibrate)
    calib_task = CalibrateExecutor(calib_cfg, model=model, valid_dataset=repeated_valid_ds)
    calib_task.run()

    # Verify both IsotonicCalibration layers inside ESMMNetwork were found and updated
    cvr_layer = model.network_op.cvr_isotonic_calibration
    ctcvr_layer = model.network_op.ctcvr_isotonic_calibration
    assert cvr_layer is not None and cvr_layer.x_knots is not None
    assert ctcvr_layer is not None and ctcvr_layer.x_knots is not None

    # Verify post-calibration inference works cleanly in both eager & tf.function graph mode
    out_eager = model(inputs, training=False)
    for key in ("ctr_prob", "cvr_prob", "ctcvr_prob"):
        arr = out_eager[key].numpy()
        assert np.all(np.isfinite(arr))
        assert np.all((arr >= 0.0) & (arr <= 1.0))

    @tf.function
    def _traced_infer(x):
        return model(x, training=False)

    out_graph = _traced_infer({k: tf.constant(v) for k, v in inputs.items()})
    np.testing.assert_allclose(
        out_eager["ctcvr_prob"].numpy(),
        out_graph["ctcvr_prob"].numpy(),
        rtol=1e-3,
        atol=1e-3,
    )


def test_counterfactual_bypasses_flat_isotonic_calibration():
    """Verify bypass_calibration=True avoids flat isotonic staircase killing CVR/CTCVR deltas."""
    from utils.esmm_attribution_eval import ESMMCounterfactualEvaluator

    cfg = _load_esmm_cfg()
    model = ModelBuilder.build(_make_fast_model_cfg(cfg))
    inputs, labels = _make_synthetic_batch(cfg, num_samples=16, seed=101)
    seq_key = cfg.model["feature"]["click_slot_seq_name"]
    cur_key = cfg.model["feature"]["current_slot_name"]
    inputs[cur_key] = np.full((16, 1), 101, dtype=np.int64)
    hist = np.zeros((16, 20), dtype=np.int64)
    hist[:, 0] = 201
    hist[:, 1] = 202
    inputs[seq_key] = hist

    # Build model & install a flat constant IsotonicCalibration plateau
    _ = model(inputs, training=False)
    model.network_op.cvr_isotonic_calibration.update_calib_params(
        np.array([0.0, 1.0], dtype=np.float32),
        np.array([0.2, 0.2], dtype=np.float32),
    )
    model.network_op.ctcvr_isotonic_calibration.update_calib_params(
        np.array([0.0, 1.0], dtype=np.float32),
        np.array([0.1, 0.1], dtype=np.float32),
    )

    # Without bypassing calibration: flat plateau crushes CVR & CTCVR deltas to exact 0.0
    eval_calibrated = ESMMCounterfactualEvaluator(model=model, bypass_calibration=False, seed=42)
    res_cal = eval_calibrated.evaluate_samples(inputs, labels=labels, modes=("loo", "replace"), num_replace_samples=2)
    df_cal = res_cal["slot_summary"]
    np.testing.assert_allclose(df_cal["loo_delta_cvr"].to_numpy(), 0.0, atol=1e-7)
    np.testing.assert_allclose(df_cal["loo_delta_ctcvr"].to_numpy(), 0.0, atol=1e-7)

    # With bypass_calibration=True (default): smooth pre-calibration probabilities preserve non-zero deltas
    eval_raw = ESMMCounterfactualEvaluator(model=model, bypass_calibration=True, seed=42)
    res_raw = eval_raw.evaluate_samples(inputs, labels=labels, modes=("loo", "replace"), num_replace_samples=2)
    df_raw = res_raw["slot_summary"]
    assert res_raw["global_stats"]["bypass_calibration"] is True
    assert np.any(np.abs(df_raw["loo_delta_cvr"].to_numpy()) > 1e-6)
    assert np.any(np.abs(df_raw["loo_delta_ctcvr"].to_numpy()) > 1e-6)
    assert np.any(np.abs(df_raw["replace_delta_ctcvr"].to_numpy()) > 1e-6)


def test_length_preserving_replacement_counterfactual_and_mean_columns():
    """Verify length-preserving replacement produces symmetric relative contrast without length bias
    and populates all mean, logit, and share columns."""
    from utils.esmm_attribution_eval import ESMMCounterfactualEvaluator, compare_with_attribution_shapley

    cfg = _load_esmm_cfg()
    model = ModelBuilder.build(_make_fast_model_cfg(cfg))
    inputs, labels = _make_synthetic_batch(cfg, num_samples=20, seed=102)
    seq_key = cfg.model["feature"]["click_slot_seq_name"]
    cur_key = cfg.model["feature"]["current_slot_name"]

    # Every sample has exact 2 slots (401, 402) in history -> replacing 401 always draws 402 and vice versa
    inputs[cur_key] = np.full((20, 1), 400, dtype=np.int64)
    hist = np.zeros((20, 20), dtype=np.int64)
    hist[:, 0] = 401
    hist[:, 1] = 402
    inputs[seq_key] = hist

    evaluator = ESMMCounterfactualEvaluator(model=model, bypass_calibration=True, seed=42)
    res = evaluator.evaluate_samples(
        inputs,
        labels=labels,
        modes=("loo", "replace", "shapley"),
        num_permutations=4,
        num_replace_samples=3,
    )
    df = res["slot_summary"]

    expected_new_cols = {
        "direct_mean_ctcvr",
        "loo_mean_delta_cvr",
        "loo_mean_delta_ctr",
        "loo_mean_delta_cvr_logit",
        "loo_mean_delta_ctr_logit",
        "replace_delta_ctcvr",
        "replace_delta_cvr",
        "replace_delta_ctr",
        "replace_mean_delta_ctcvr",
        "replace_mean_delta_cvr",
        "replace_mean_delta_ctr",
        "replace_mean_delta_cvr_logit",
        "replace_mean_delta_ctr_logit",
        "shapley_mean_assist_ctcvr",
        "esmm_total_replace",
        "esmm_mean_total_replace",
        "esmm_mean_total_shapley",
        "esmm_replace_share",
    }
    assert expected_new_cols.issubset(set(df.columns))
    for col in expected_new_cols:
        assert np.all(np.isfinite(df[col].to_numpy()))

    # Per-occurrence mean probability deltas must stay strictly within [-1, 1]
    assert np.all(np.abs(df["replace_mean_delta_ctcvr"].to_numpy()) <= 1.0)
    assert np.all(np.abs(df["loo_mean_delta_cvr"].to_numpy()) <= 1.0)

    # Verify compare_with_attribution_shapley automatically evaluates replacement & mean columns
    comp = compare_with_attribution_shapley(df, {"400": 0.5, "401": 0.3, "402": 0.2})
    for col in ("replace_mean_delta_ctcvr", "replace_mean_delta_cvr_logit", "esmm_mean_total_shapley"):
        assert col in comp["metrics_by_column"]


def test_streaming_dataset_matches_single_shot_and_preserves_shapley_efficiency():
    """Verify O(1)-memory streaming across multiple dataset batches & tiny flush chunks
    produces exact LOO values and exact global Shapley conservation."""
    from utils.esmm_attribution_eval import ESMMCounterfactualEvaluator

    cfg = _load_esmm_cfg()
    model = ModelBuilder.build(_make_fast_model_cfg(cfg))
    inputs, labels = _make_synthetic_batch(cfg, num_samples=24, seed=202)
    seq_key = cfg.model["feature"]["click_slot_seq_name"]
    cur_key = cfg.model["feature"]["current_slot_name"]
    rng = np.random.default_rng(202)
    slot_pool = np.array([701, 702, 703, 704], dtype=np.int64)
    inputs[cur_key] = rng.choice(slot_pool, size=(24, 1))
    hist = np.zeros((24, 20), dtype=np.int64)
    for i in range(24):
        hist[i, :3] = rng.choice(slot_pool, size=3, replace=False)
    inputs[seq_key] = hist

    # Tiny batch_size (6) and tiny inference_batch_size (5) force frequent streaming flushes
    ds = _to_tf_dataset(inputs, labels, batch_size=6)
    eval_stream = ESMMCounterfactualEvaluator(model=model, inference_batch_size=5, seed=42)
    res_stream = eval_stream.evaluate_dataset(
        ds,
        modes=("loo", "replace", "shapley"),
        num_permutations=4,
        num_replace_samples=2,
        log_interval=2,
    )

    eval_full = ESMMCounterfactualEvaluator(model=model, inference_batch_size=64, seed=42)
    res_full = eval_full.evaluate_samples(
        inputs,
        labels=labels,
        modes=("loo", "replace", "shapley"),
        num_permutations=4,
        num_replace_samples=2,
    )

    df_s = res_stream["slot_summary"].set_index("slot_id").sort_index()
    df_f = res_full["slot_summary"].set_index("slot_id").sort_index()

    # Exact match on deterministic columns (counts, direct credit, LOO delta)
    np.testing.assert_array_equal(df_s["imp_cnt"].to_numpy(), df_f["imp_cnt"].to_numpy())
    np.testing.assert_array_equal(df_s["history_appear_cnt"].to_numpy(), df_f["history_appear_cnt"].to_numpy())
    np.testing.assert_allclose(df_s["direct_ctcvr_credit"].to_numpy(), df_f["direct_ctcvr_credit"].to_numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(df_s["loo_delta_ctcvr"].to_numpy(), df_f["loo_delta_ctcvr"].to_numpy(), rtol=1e-5, atol=1e-5)

    # Exact global Shapley conservation in streaming mode
    gs = res_stream["global_stats"]
    assert gs["num_samples"] == 24
    assert gs["total_shapley_assist_ctcvr"] == pytest.approx(gs["total_history_lift_ctcvr"], abs=1e-5)
    assert gs["total_esmm_shapley"] == pytest.approx(gs["total_baseline_ctcvr"], abs=1e-5)
