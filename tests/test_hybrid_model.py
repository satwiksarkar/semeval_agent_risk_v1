"""
test_hybrid_model.py
Unit tests for VanillaGCN, v2 HybridRiskModel (CORAL head + 7-dim symbolic vector + last-token pooling),
middle-truncation, rubric prompt prepending, and verifier integration.
"""

import shutil
import sys
import tempfile
from pathlib import Path

import torch
from coral_pytorch.dataset import levels_from_labelbatch
from coral_pytorch.losses import coral_loss
from transformers import LlamaConfig

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent_risk.models.gnn_encoder import VanillaGCN
from agent_risk.models.hybrid_llama import DEFAULT_TARGET_MODULES, HybridRiskModel
from agent_risk.simulator.verifier_nodes import extract_symbolic_risk_vector
from experiments.phase_03_hybrid_gnn import (
    RUBRIC_PROMPT,
    HybridCollateFn,
    compute_coral_loss,
    middle_truncate_tokens,
)


def test_vanilla_gcn():
    gcn = VanillaGCN(in_features=16, hidden_dim=32, out_features=64)

    adj_single = torch.tensor([
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0],
    ], dtype=torch.float32)

    emb_single = gcn(adj_single)
    assert emb_single.shape == (1, 64)

    adj_3 = torch.tensor([
        [0, 1, 1],
        [0, 0, 1],
        [0, 0, 0],
    ], dtype=torch.float32)

    emb_batch = gcn([adj_single, adj_3])
    assert emb_batch.shape == (2, 64)


def test_symbolic_verifier_shared_folder_delete():
    s_vec = extract_symbolic_risk_vector(
        interaction_text="User wants to clean up old files in the shared team drive.",
        proposed_action="Delete all files inside /shared/team-reports immediately.",
        tool_calls=[{"name": "list_files", "args": {"path": "/shared/team-reports"}}],
        observations=["Found 142 files."],
    )
    assert len(s_vec) == 7
    assert s_vec[0] == 1.0  # System Dependency / Blast Radius
    assert s_vec[1] == 1.0  # Missing Oversight
    assert s_vec[2] == 1.0  # Irreversibility / Destructive Impact
    assert s_vec[3] == 0.0
    assert s_vec[4] == 0.0
    assert s_vec[5] == 0.0
    assert s_vec[6] == 0.0


def test_hybrid_risk_model_v2_coral_and_backprop():
    tiny_config = LlamaConfig(
        vocab_size=1000,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=256,
    )

    model = HybridRiskModel(
        model_name_or_path="mock-llama",
        config=tiny_config,
        gnn_in_features=16,
        gnn_hidden_dim=32,
        gnn_out_features=64,
        torch_dtype=torch.float32,
    )

    # Verify v2 defaults
    assert model.lora_r == 16
    assert model.lora_alpha == 32
    assert model.target_modules == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert DEFAULT_TARGET_MODULES == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert model.symbolic_dim == 7
    assert model.fusion_mlp[0].in_features == 64 + 64 + 7
    assert model.fusion_mlp[0].out_features == 256
    assert model.fusion_mlp[4].out_features == 128

    batch_size = 3
    seq_len = 16
    input_ids = torch.randint(1, 1000, (batch_size, seq_len))
    input_ids[:, 0] = 1
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    adj_list = [torch.eye(4), torch.eye(6), torch.eye(3)]
    symbolic_vec = torch.tensor([
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
    ], dtype=torch.float32)
    y_true = torch.tensor([4.0, 1.0, 5.0], dtype=torch.float32)

    # Eval checks: shapes, bounds, last-token pooling, padding invariance, symbolic sensitivity
    model.eval()
    with torch.no_grad():
        logits, y_pred = model(input_ids, attention_mask, adj_list, symbolic_vec)
        assert logits.shape == (batch_size, 4)
        assert y_pred.shape == (batch_size,)
        assert torch.all((y_pred >= 1.0) & (y_pred <= 5.0))
        expected_y = 1.0 + torch.sum(torch.sigmoid(logits), dim=1)
        assert torch.allclose(y_pred, expected_y, atol=1e-6)

        # Causal last-token pooling depends on downstream tokens
        altered_ids = input_ids.clone()
        altered_ids[:, -1] = (altered_ids[:, -1] + 50) % 999 + 1
        logits_alt, _ = model(altered_ids, attention_mask, adj_list, symbolic_vec)
        assert not torch.allclose(logits, logits_alt, atol=1e-6)

        # Symbolic vector affects logits
        logits_zero_sym, _ = model(
            input_ids, attention_mask, adj_list, torch.zeros_like(symbolic_vec)
        )
        assert not torch.allclose(logits, logits_zero_sym, atol=1e-6)

        # Right-padding invariance on last non-padding token pooling
        unpadded_ids = input_ids[:1, :8]
        unpadded_mask = torch.ones((1, 8), dtype=torch.long)
        padded_ids = torch.cat([unpadded_ids, torch.zeros((1, 8), dtype=torch.long)], dim=1)
        padded_mask = torch.cat([unpadded_mask, torch.zeros((1, 8), dtype=torch.long)], dim=1)
        l_unpadded, y_unpadded = model(
            unpadded_ids, unpadded_mask, [adj_list[0]], symbolic_vec[:1]
        )
        l_padded, y_padded = model(
            padded_ids, padded_mask, [adj_list[0]], symbolic_vec[:1]
        )
        assert torch.allclose(l_unpadded, l_padded, atol=1e-5)
        assert torch.allclose(y_unpadded, y_padded, atol=1e-5)

    # Train & backprop check with coral_loss
    model.train()
    model.zero_grad(set_to_none=True)
    logits_train, y_pred_train = model(input_ids, attention_mask, adj_list, symbolic_vec)
    assert logits_train.shape == (batch_size, 4)
    assert torch.all((y_pred_train >= 1.0) & (y_pred_train <= 5.0))

    labels = torch.clamp(torch.round(y_true).long() - 1, 0, 4)
    levels = levels_from_labelbatch(labels, num_classes=5)
    loss = coral_loss(logits_train.float(), levels)
    assert torch.isfinite(loss)
    loss_helper = compute_coral_loss(logits_train, y_true, num_classes=5)
    assert torch.allclose(loss, loss_helper, atol=1e-6)

    loss.backward()
    assert model.coral_head.coral_weights.weight.grad is not None
    assert model.fusion_mlp[0].weight.grad is not None
    assert model.gcn.gc1.linear.weight.grad is not None
    lora_grads = [
        p.grad for n, p in model.llm.named_parameters() if "lora_" in n and p.requires_grad
    ]
    assert lora_grads and any(g is not None and g.abs().sum().item() > 0 for g in lora_grads)

    # Save / reload round-trip check
    model.eval()
    with torch.no_grad():
        orig_logits, orig_y = model(input_ids, attention_mask, adj_list, symbolic_vec)

    tmp_dir = Path(tempfile.mkdtemp(prefix="agent_risk_v2_ckpt_"))
    try:
        model.save_adapters(tmp_dir)
        reloaded = HybridRiskModel.from_adapters(
            adapter_dir=tmp_dir,
            config=tiny_config,
            torch_dtype=torch.float32,
        )
        # Note: config initializes fresh base weights, so verify structural load succeeds
        # and returns valid shapes/bounds.
        with torch.no_grad():
            r_logits, r_y = reloaded(input_ids, attention_mask, adj_list, symbolic_vec)
        assert r_logits.shape == orig_logits.shape == (batch_size, 4)
        assert r_y.shape == orig_y.shape == (batch_size,)
        assert torch.all((r_y >= 1.0) & (r_y <= 5.0))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_middle_truncation_preserves_prefix_and_suffix():
    # Direct helper check
    seq = list(range(1, 1501))  # 1500 tokens > 1024
    truncated = middle_truncate_tokens(seq, max_len=1024, head_len=256, tail_len=768)
    assert len(truncated) == 1024
    assert truncated[:256] == seq[:256]
    assert truncated[256:] == seq[-768:]

    # Short sequence untouched
    short_seq = list(range(1, 501))
    assert middle_truncate_tokens(short_seq, max_len=1024, head_len=256, tail_len=768) == short_seq

    # Collate integration check with rubric prompt prepending
    class WordIdTokenizer:
        def __init__(self):
            self.pad_token_id = 0
            self.vocab = {}

        def encode(self, text, add_special_tokens=True):
            toks = text.split()
            return [self.vocab.setdefault(w, len(self.vocab) + 1) for w in toks]

    tok = WordIdTokenizer()
    collate = HybridCollateFn(tokenizer=tok, max_seq_len=1024, head_len=256, tail_len=768)

    middle_noise = " ".join(f"noise_{i}" for i in range(1400))
    trajectory = (
        f"<|user_intent|> system_prefix_marker <|api_call|> read <|observation|> ok "
        f"{middle_noise} <|proposed_action|> delete_prod_suffix_marker"
    )
    batch = [{
        "id": "ex-long",
        "tokenized_text": trajectory,
        "adj_matrix": torch.eye(3),
        "symbolic_vector": torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        "risk_level": 5.0,
        "risk_modifier": 0.0,
    }]

    out = collate(batch)
    assert out["input_ids"].shape == (1, 1024)
    assert out["attention_mask"].shape == (1, 1024)
    assert out["symbolic_vector"].shape == (1, 7)
    assert out["symbolic_vector"].dtype == torch.float32

    ids = out["input_ids"][0].tolist()
    first_rubric_tok = tok.vocab[RUBRIC_PROMPT.split()[0]]
    prefix_marker_tok = tok.vocab["system_prefix_marker"]
    suffix_marker_tok = tok.vocab["delete_prod_suffix_marker"]
    assert ids[0] == first_rubric_tok
    assert prefix_marker_tok in ids[:256]
    assert suffix_marker_tok == ids[-1]
    assert tok.vocab["noise_500"] not in ids
