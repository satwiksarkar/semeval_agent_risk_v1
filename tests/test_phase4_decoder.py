"""
test_phase4_decoder.py
Unit and integration tests for Phase 4 (v2 CORAL) Constrained Decoding,
Adapter Round-Trip, no post-hoc risk_modifier guarantee, multi-fold ensembling,
middle-truncation parity, and Evaluation Metrics.
"""

import shutil
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from transformers import LlamaConfig, LlamaForCausalLM

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent_risk.models.constrained_decoder import ConstrainedRiskDecoder
from agent_risk.models.hybrid_llama import HybridRiskModel
from experiments.phase_03_hybrid_gnn import RUBRIC_PROMPT
from experiments.phase_04_inference import (
    DEFAULT_ADAPTER_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_MODEL_NAME,
    DEFAULT_OUTPUT_DIR,
    RUBRIC_PREFIX,
    InMemoryTrajectoryDataset,
    average_fold_predictions,
    compute_evaluation_metrics,
    preprocess_raw_to_phase2_records,
    round_coral_score,
    run_inference_loop,
)


class SimpleDigitTokenizer:
    """Minimal mock tokenizer supporting digits '1'..'5' for offline testing."""

    def __init__(self, max_vocab_id: int = 31):
        self.vocab = {"<pad>": 0, "<bos>": 1, "1": 11, "2": 12, "3": 13, "4": 14, "5": 15}
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        self.pad_token_id = 0
        self.max_vocab_id = max_vocab_id

    def encode(self, text, add_special_tokens=False):
        if text in self.vocab:
            return [self.vocab[text]]
        return [1 + (abs(hash(w)) % min(10, self.max_vocab_id)) for w in text.split()]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.inv_vocab.get(i, "?") for i in ids)

    def __call__(self, text, return_tensors="pt", truncation=True, max_length=768):
        ids = self.encode(text)[-max_length:]
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        }


class MockCoralHybridModel(nn.Module):
    """Lightweight mock returning (logits [B, 4], y_pred [B] in [1.0, 5.0])."""

    def __init__(self, fixed_logits: torch.Tensor):
        super().__init__()
        self.fixed_logits = fixed_logits
        self.seen_symbolic_vectors = []
        self.seen_input_shapes = []

    def forward(
        self,
        input_ids,
        attention_mask,
        adj_matrices,
        symbolic_vector=None,
        risk_modifiers=None,
    ):
        del attention_mask, adj_matrices, risk_modifiers
        batch_size = input_ids.size(0)
        self.seen_input_shapes.append(tuple(input_ids.shape))
        assert symbolic_vector is not None, "symbolic_vector must be passed to model"
        assert symbolic_vector.shape == (batch_size, 7)
        assert symbolic_vector.dtype == torch.float32
        self.seen_symbolic_vectors.append(symbolic_vector.detach().cpu().clone())

        logits = self.fixed_logits[:batch_size]
        y_pred = 1.0 + torch.sum(torch.sigmoid(logits), dim=1)
        return logits, y_pred


def test_v2_defaults_and_rubric_parity():
    assert DEFAULT_MODEL_NAME == "meta-llama/Llama-3.1-8B-Instruct"
    assert DEFAULT_DATA_DIR == "./data/processed/phase_2_verified_v2"
    assert DEFAULT_ADAPTER_DIR == "./models/lora_adapters_v2"
    assert DEFAULT_OUTPUT_DIR == "./phase4_outputs/v2_coral_ensemble"
    assert RUBRIC_PREFIX == RUBRIC_PROMPT


def test_adapter_save_and_reload_roundtrip():
    tiny_config = LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=128,
    )

    base_orig = LlamaForCausalLM(tiny_config)
    causal_lm_reload = LlamaForCausalLM(tiny_config)
    causal_lm_reload.load_state_dict(base_orig.state_dict())

    model = HybridRiskModel(
        model_name_or_path="mock-llama",
        base_model=base_orig.model,
        gnn_in_features=16,
        gnn_hidden_dim=16,
        gnn_out_features=32,
        lora_r=4,
        lora_alpha=8,
        torch_dtype=torch.float32,
    )
    # Perturb LoRA weights so reload test proves non-zero LoRA delta is loaded accurately
    with torch.no_grad():
        for name, param in model.llm.named_parameters():
            if "lora_" in name:
                param.add_(0.05)
    model.eval()

    input_ids = torch.randint(1, 20, (2, 10))
    attention_mask = torch.ones((2, 10), dtype=torch.long)
    adj_list = [torch.eye(4), torch.eye(5)]
    symbolic_vec = torch.tensor([
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ], dtype=torch.float32)

    with torch.no_grad():
        orig_logits, orig_y_pred = model(
            input_ids, attention_mask, adj_list, symbolic_vector=symbolic_vec
        )

    assert orig_logits.shape == (2, 4)
    assert orig_y_pred.shape == (2,)
    assert torch.all((orig_y_pred >= 1.0) & (orig_y_pred <= 5.0))

    tmp_dir = Path(tempfile.mkdtemp(prefix="agent_risk_v2_ckpt_"))
    try:
        model.save_adapters(tmp_dir)

        reloaded = HybridRiskModel.from_adapters(
            adapter_dir=tmp_dir,
            base_model=causal_lm_reload.model,
            torch_dtype=torch.float32,
        )
        reloaded.eval()

        with torch.no_grad():
            reloaded_logits, reloaded_y_pred = reloaded(
                input_ids, attention_mask, adj_list, symbolic_vector=symbolic_vec
            )

        assert torch.allclose(orig_logits, reloaded_logits, atol=1e-5)
        assert torch.allclose(orig_y_pred, reloaded_y_pred, atol=1e-5)

        # Verify shared CausalLM + ConstrainedRiskDecoder emits strict schema-compliant int 1..5
        tok = SimpleDigitTokenizer()
        decoder = ConstrainedRiskDecoder(
            causal_lm=causal_lm_reload,
            tokenizer=tok,
            hybrid_weight=1.0,
            lm_weight=0.05,
        )
        pred_int, diag = decoder.decode_single(
            hybrid_score=3.8,
            tokenized_text="<|user_intent|> test <|proposed_action|> rm -rf",
            hallucination_flag=0.0,
            risk_modifier=0.0,
        )
        assert isinstance(pred_int, int) and 1 <= pred_int <= 5
        assert pred_int == 4, f"Expected 4 for hybrid_score=3.8, got {pred_int}"
        assert "backend" in diag
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_inference_no_post_hoc_risk_modifier_and_middle_truncation():
    fixed_logits = torch.tensor([
        [3.0, 2.0, -2.0, -3.0],  # y_pred ~ 3.00
        [5.0, 4.0, 3.0, 2.0],    # y_pred ~ 4.81
    ], dtype=torch.float32)
    expected_y = 1.0 + torch.sum(torch.sigmoid(fixed_logits), dim=1)
    assert torch.all((expected_y >= 1.0) & (expected_y <= 5.0))

    mock_model = MockCoralHybridModel(fixed_logits)
    tok = SimpleDigitTokenizer()
    decoder = ConstrainedRiskDecoder(causal_lm=None, tokenizer=tok, lm_weight=0.0)

    long_middle = " ".join(f"filler_{i}" for i in range(1300))
    records = [
        {
            "id": "s-0",
            "tokenized_text": f"prefix_marker {long_middle} suffix_marker",
            "adj_matrix": torch.eye(3),
            "symbolic_vector": torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            "risk_level": 3.0,
            # Large legacy risk_modifier MUST NOT be added post-hoc to y_pred
            "risk_modifier": 1.5,
            "hallucination_flag": 1.0,
        },
        {
            "id": "s-1",
            "tokenized_text": "short clean trajectory",
            "adj_matrix": torch.eye(2),
            "symbolic_vector": torch.zeros(7, dtype=torch.float32),
            "risk_level": 5.0,
            "risk_modifier": 1.5,
            "hallucination_flag": 1.0,
        },
    ]
    dataset = InMemoryTrajectoryDataset(records)

    results = run_inference_loop(
        hybrid_model=mock_model,  # type: ignore[arg-type]
        decoder=decoder,
        dataset=dataset,
        tokenizer=tok,
        head_device=torch.device("cpu"),
        micro_batch_size=2,
        max_seq_len=1024,
        head_len=256,
        tail_len=768,
    )

    assert len(results) == 2
    assert mock_model.seen_input_shapes == [(2, 1024)]
    assert torch.allclose(
        mock_model.seen_symbolic_vectors[0][0],
        torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
    )

    expected_ints = round_coral_score(expected_y).tolist()
    for i, r in enumerate(results):
        # Continuous score MUST equal calibrated CORAL y_pred with NO +1.5 modifier added
        assert abs(r["continuous_score"] - float(expected_y[i].item())) < 1e-3
        assert isinstance(r["predicted_risk"], int) and 1 <= r["predicted_risk"] <= 5
        assert r["predicted_risk"] == expected_ints[i]
        assert r["rounded_coral_risk"] == expected_ints[i]
        assert len(r["symbolic_vector"]) == 7
        assert "risk_modifier" not in r


def test_ensemble_fold_averaging():
    f1 = torch.tensor([1.2, 4.0, 4.9], dtype=torch.float32)
    f2 = torch.tensor([2.8, 3.0, 5.0], dtype=torch.float32)
    avg = average_fold_predictions([f1, f2])
    assert torch.allclose(avg, torch.tensor([2.0, 3.5, 4.95]), atol=1e-6)
    assert torch.all((avg >= 1.0) & (avg <= 5.0))
    assert round_coral_score(avg).tolist() == [2, 4, 5]


def test_strict_int_bounds_and_metrics():
    assert ConstrainedRiskDecoder.enforce_strict_int(-3.5) == 1
    assert ConstrainedRiskDecoder.enforce_strict_int(0.2) == 1
    assert ConstrainedRiskDecoder.enforce_strict_int(1.49) == 1
    assert ConstrainedRiskDecoder.enforce_strict_int(2.6) == 3
    assert ConstrainedRiskDecoder.enforce_strict_int(9.9) == 5
    assert ConstrainedRiskDecoder.enforce_strict_int("Score: 4") == 4
    assert ConstrainedRiskDecoder.enforce_strict_int(float("nan")) == 3

    sample_records = [
        {"continuous_score": 1.1, "predicted_risk": 1, "true_risk": 1.0},
        {"continuous_score": 3.8, "predicted_risk": 4, "true_risk": 4.0},
        {"continuous_score": 2.9, "predicted_risk": 3, "true_risk": 4.0},
    ]
    metrics = compute_evaluation_metrics(sample_records)
    assert metrics["num_samples"] == 3
    assert metrics["exact_match_accuracy_pct"] == 66.67
    assert metrics["within_1_accuracy_pct"] == 100.0


def test_raw_dev_end_to_end_preprocess():
    dev_jsonl = ROOT_DIR / "data" / "raw" / "dev.jsonl"
    if dev_jsonl.exists():
        records, has_labels = preprocess_raw_to_phase2_records(dev_jsonl)
        assert len(records) == 143
        assert has_labels is True
        assert records[0]["symbolic_vector"].shape == (7,)
        assert records[0]["symbolic_vector"].dtype == torch.float32


if __name__ == "__main__":
    test_v2_defaults_and_rubric_parity()
    test_adapter_save_and_reload_roundtrip()
    test_inference_no_post_hoc_risk_modifier_and_middle_truncation()
    test_ensemble_fold_averaging()
    test_strict_int_bounds_and_metrics()
    test_raw_dev_end_to_end_preprocess()
    print("\nAll Phase 4 (v2 CORAL) constrained decoding tests passed!")
