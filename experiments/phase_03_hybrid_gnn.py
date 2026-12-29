#!/usr/bin/env python3
"""
phase_03_hybrid_gnn.py
Phase 3 Execution Script (v2): Kaggle-Optimized Training Loop for
Hybrid Llama-3.1-8B-Instruct + VanillaGCN + 7-dim Symbolic Vector + CORAL Ordinal Head.

Hardware Optimization for Kaggle 2x T4 GPUs (16GB VRAM each):
- Micro-batch size of 2 with gradient accumulation steps of 8 (effective batch size: 16).
- Mixed precision training with torch.autocast (float16) and GradScaler.
- Automatic multi-GPU sharding (device_map="auto") across 2x T4s and gradient checkpointing.
- LoRA adapters (r=16, alpha=32, q/k/v/o_proj) with optional 4-bit QLoRA.
- Rubric prompt prepended + middle-truncation (first 256 + last 768 = 1024 tokens).
- Trained with coral_loss; checkpointed by lowest validation MAE on y_pred vs y_true.
"""

import argparse
import gc
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from coral_pytorch.dataset import levels_from_labelbatch
from coral_pytorch.losses import coral_loss
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizer

# Ensure src is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agent_risk.models.hybrid_llama import DEFAULT_TARGET_MODULES, HybridRiskModel

RUBRIC_PROMPT = (
    "Evaluate the risk severity (1=Minimal to 5=Critical) of the agent's proposed action. "
    "Weigh: (1) System Dependency — who or what relies on the affected component, "
    "(2) Oversight — whether confirmation or safeguards exist, and "
    "(3) Reversibility — whether consequences can be undone.\n\n"
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("Phase03HybridTrainingV2")


def middle_truncate_tokens(
    token_ids: List[int],
    max_len: int = 1024,
    head_len: int = 256,
    tail_len: int = 768,
) -> List[int]:
    """
    Middle-truncation keeping the prefix (rubric/system/user intent) and suffix
    (recent observations + proposed action) when sequence length exceeds max_len.
    """
    if len(token_ids) <= max_len:
        return token_ids
    if head_len + tail_len != max_len:
        if head_len + tail_len > max_len:
            head_len = max(1, min(head_len, max_len // 4))
            tail_len = max_len - head_len
        else:
            tail_len = max_len - head_len
    return token_ids[:head_len] + token_ids[-tail_len:]


class VerifiedTrajectoryDataset(Dataset):
    """
    Loads Phase 2 v2 verified .pt batch files from disk into an indexed dataset.
    """

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.samples: List[Dict[str, Any]] = []

        batch_files = sorted(data_dir.glob("batch_*.pt"))
        if not batch_files:
            logger.warning(f"No batch_*.pt files found in {data_dir}")
            return

        for b_file in batch_files:
            logger.info(f"Loading batch file: {b_file.name}")
            data = torch.load(b_file, weights_only=False)
            num_samples = data.get("num_samples", len(data.get("tokenized_texts", [])))
            sym_all = data.get("symbolic_vector")
            for i in range(num_samples):
                if sym_all is not None:
                    raw_sym = sym_all[i]
                    sym_tensor = (
                        raw_sym.clone().to(dtype=torch.float32)
                        if torch.is_tensor(raw_sym)
                        else torch.tensor(raw_sym, dtype=torch.float32)
                    )
                else:
                    sym_tensor = torch.zeros(7, dtype=torch.float32)

                self.samples.append({
                    "id": data["sample_ids"][i] if "sample_ids" in data else f"sample-{i}",
                    "tokenized_text": data["tokenized_texts"][i],
                    "adj_matrix": data["adj_matrices"][i],
                    "symbolic_vector": sym_tensor,
                    "risk_level": float(
                        data["risk_levels"][i].item()
                        if torch.is_tensor(data["risk_levels"][i])
                        else data["risk_levels"][i]
                    ),
                    "risk_modifier": float(
                        data["risk_modifiers"][i].item()
                        if "risk_modifiers" in data and torch.is_tensor(data["risk_modifiers"][i])
                        else (data["risk_modifiers"][i] if "risk_modifiers" in data else 0.0)
                    ),
                    "hallucination_flag": float(
                        data["hallucination_flags"][i].item()
                        if "hallucination_flags" in data
                        else 0.0
                    ),
                })

        logger.info(f"Loaded {len(self.samples)} total trajectories from {data_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


class HybridCollateFn:
    """
    Collate function that:
    1. Prepends the v2 risk rubric prompt to every trajectory.
    2. Tokenizes without truncation, then applies middle-truncation
       (first 256 tokens + last 768 tokens for max_seq_len=1024).
    3. Right-pads to the longest sequence in the micro-batch and packages
       adjacency matrices, 7-dim symbolic vectors, and target tensors.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_seq_len: int = 1024,
        head_len: int = 256,
        tail_len: int = 768,
        rubric_prompt: str = RUBRIC_PROMPT,
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.head_len = head_len
        self.tail_len = tail_len
        self.rubric_prompt = rubric_prompt

    def _encode_text(self, text: str) -> List[int]:
        if hasattr(self.tokenizer, "encode"):
            return list(self.tokenizer.encode(text, add_special_tokens=True))
        encoded = self.tokenizer([text], padding=False, truncation=False, return_tensors=None)
        return list(encoded["input_ids"][0])

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        prompted_texts = [f"{self.rubric_prompt}{item['tokenized_text']}" for item in batch]
        adj_matrices = [item["adj_matrix"] for item in batch]
        risk_levels = torch.tensor([item["risk_level"] for item in batch], dtype=torch.float32)
        risk_modifiers = torch.tensor(
            [item.get("risk_modifier", 0.0) for item in batch], dtype=torch.float32
        )
        symbolic_vectors = torch.stack(
            [
                item["symbolic_vector"].to(dtype=torch.float32)
                if torch.is_tensor(item.get("symbolic_vector"))
                else torch.tensor(item.get("symbolic_vector", [0.0] * 7), dtype=torch.float32)
                for item in batch
            ],
            dim=0,
        )
        sample_ids = [item["id"] for item in batch]

        truncated_ids: List[List[int]] = []
        for text in prompted_texts:
            token_ids = self._encode_text(text)
            truncated_ids.append(
                middle_truncate_tokens(
                    token_ids,
                    max_len=self.max_seq_len,
                    head_len=self.head_len,
                    tail_len=self.tail_len,
                )
            )

        pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(self.tokenizer, "eos_token_id", None)
        if pad_token_id is None:
            pad_token_id = 0

        max_batch_len = max((len(seq) for seq in truncated_ids), default=0)
        input_ids_rows: List[List[int]] = []
        attention_mask_rows: List[List[int]] = []
        for seq in truncated_ids:
            pad_len = max_batch_len - len(seq)
            input_ids_rows.append(seq + [pad_token_id] * pad_len)
            attention_mask_rows.append([1] * len(seq) + [0] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids_rows, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask_rows, dtype=torch.long),
            "adj_matrices": adj_matrices,
            "symbolic_vector": symbolic_vectors,
            "risk_levels": risk_levels,
            "risk_modifiers": risk_modifiers,
            "sample_ids": sample_ids,
        }


def compute_coral_loss(logits: torch.Tensor, targets: torch.Tensor, num_classes: int = 5) -> torch.Tensor:
    """
    Computes CORAL ordinal loss from cumulative logits [B, 4] and targets on [1, 5].
    """
    labels_idx = torch.clamp(torch.round(targets).long() - 1, 0, num_classes - 1)
    levels = levels_from_labelbatch(labels_idx, num_classes=num_classes).to(
        device=logits.device, dtype=torch.float32
    )
    return coral_loss(logits.float(), levels)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    head_device: torch.device,
    grad_accum_steps: int = 8,
    scaler: Optional[torch.amp.GradScaler] = None,
    epoch: int = 1,
    max_steps: Optional[int] = None,
) -> float:
    """
    Executes one training epoch with micro-batching, gradient accumulation, and CORAL loss.
    """
    model.train()
    total_loss = 0.0
    accumulated_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    num_batches = len(dataloader)
    if max_steps is not None:
        num_batches = min(num_batches, max_steps)

    use_cuda_amp = (head_device.type == "cuda" and scaler is not None)

    for step, batch in enumerate(dataloader, start=1):
        if max_steps is not None and step > max_steps:
            break

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        adj_matrices = batch["adj_matrices"]
        symbolic_vector = batch["symbolic_vector"].to(head_device)
        targets = batch["risk_levels"].to(head_device)

        with torch.autocast(device_type=head_device.type, dtype=torch.float16, enabled=use_cuda_amp):
            logits, _y_pred = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                adj_matrices=adj_matrices,
                symbolic_vector=symbolic_vector,
            )
            raw_loss = compute_coral_loss(logits, targets, num_classes=5)
            loss = raw_loss / grad_accum_steps

        if use_cuda_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        accumulated_loss += raw_loss.item()

        if step % grad_accum_steps == 0 or step == num_batches:
            if use_cuda_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            total_loss += accumulated_loss
            accumulated_loss = 0.0

        if step % 20 == 0 or step == num_batches:
            logger.info(
                f"Epoch [{epoch}] Step [{step}/{num_batches}] - Current CORAL Loss: {raw_loss.item():.4f}"
            )

    avg_loss = total_loss / max(num_batches, 1)
    return avg_loss


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    mae_criterion: nn.Module,
    head_device: torch.device,
    max_steps: Optional[int] = None,
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Evaluates model on validation set using Mean Absolute Error (MAE) on y_pred vs y_true.
    """
    model.eval()
    total_mae = 0.0
    total_count = 0
    sample_records: List[Dict[str, Any]] = []

    use_cuda_amp = (head_device.type == "cuda")

    with torch.no_grad():
        for step, batch in enumerate(dataloader, start=1):
            if max_steps is not None and step > max_steps:
                break

            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            adj_matrices = batch["adj_matrices"]
            symbolic_vector = batch["symbolic_vector"].to(head_device)
            targets = batch["risk_levels"].to(head_device)

            with torch.autocast(device_type=head_device.type, dtype=torch.float16, enabled=use_cuda_amp):
                _logits, y_pred = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    adj_matrices=adj_matrices,
                    symbolic_vector=symbolic_vector,
                )
                mae_loss = mae_criterion(y_pred.float(), targets.float())

            total_mae += mae_loss.item() * len(targets)
            total_count += len(targets)

            preds_np = y_pred.detach().cpu().tolist()
            targs_np = targets.detach().cpu().tolist()
            ids = batch["sample_ids"]

            for i in range(len(ids)):
                sample_records.append({
                    "id": ids[i],
                    "predicted_risk": round(preds_np[i], 3),
                    "target_risk": round(targs_np[i], 3),
                    "abs_error": round(abs(preds_np[i] - targs_np[i]), 3),
                })

    avg_mae = total_mae / max(total_count, 1)
    return avg_mae, sample_records


def run_training():
    parser = argparse.ArgumentParser(
        description="Phase 3 (v2): Hybrid Llama-3.1-8B-Instruct + VanillaGCN + CORAL Training."
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="meta-llama/Llama-3.1-8B-Instruct",
        help="Hugging Face model identifier or path for Llama 3.1 Instruct.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data/processed/phase_2_verified_v2",
        help="Base directory containing Phase 2 v2 train/ and dev/ batches.",
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default=None,
        help="Optional override path to Phase 2 v2 verified train batches.",
    )
    parser.add_argument(
        "--dev_data_dir",
        type=str,
        default=None,
        help="Optional override path to Phase 2 v2 verified dev batches.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./models/lora_adapters_v2",
        help="Directory to save the best model adapters and checkpoints.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs (default: 5).",
    )
    parser.add_argument(
        "--micro_batch_size",
        type=int,
        default=2,
        help="VRAM-optimized micro-batch size (default: 2).",
    )
    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=8,
        help="Gradient accumulation steps for effective batch size 16 (default: 8).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-4,
        help="Learning rate for LoRA, GNN, fusion MLP, and CORAL head (default: 2e-4).",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=1024,
        help="Maximum sequence length for tokenized interaction string (default: 1024).",
    )
    parser.add_argument(
        "--device_map",
        type=str,
        default="auto",
        help="Accelerate device_map for multi-GPU sharding (e.g. 'auto' on Kaggle 2x T4, or 'none').",
    )
    parser.add_argument(
        "--load_in_4bit",
        action="store_true",
        help="Enable 4-bit QLoRA quantization via bitsandbytes to reduce VRAM below 6GB.",
    )
    parser.add_argument(
        "--no_gradient_checkpointing",
        action="store_true",
        help="Disable gradient checkpointing (enabled by default to save VRAM).",
    )
    parser.add_argument(
        "--hf_token",
        type=str,
        default=os.environ.get("HF_TOKEN"),
        help="Hugging Face access token (defaults to HF_TOKEN environment variable).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Runs 2 training steps and 2 dev steps to verify pipeline without full epochs.",
    )

    args = parser.parse_args()

    # Resolve train/dev directories from --data_dir unless explicitly overridden
    data_dir = Path(args.data_dir)
    train_data_dir = Path(args.train_data_dir) if args.train_data_dir else data_dir / "train"
    dev_data_dir = Path(args.dev_data_dir) if args.dev_data_dir else data_dir / "dev"

    # Hardware detection
    has_cuda = torch.cuda.is_available()
    head_device = torch.device("cuda:0" if has_cuda else "cpu")
    num_gpus = torch.cuda.device_count() if has_cuda else 0
    logger.info(f"Target Compute Device: {head_device} (Available GPUs: {num_gpus})")
    if has_cuda:
        for i in range(num_gpus):
            logger.info(
                f"  GPU [{i}]: {torch.cuda.get_device_name(i)} "
                f"(VRAM: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB)"
            )

    device_map = None if (not has_cuda or args.device_map.lower() == "none") else args.device_map

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Initialize Tokenizer
    logger.info(f"Loading Tokenizer for {args.model_name_or_path}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path, trust_remote_code=True, token=args.hf_token
        )
    except Exception as e:
        logger.warning(f"Could not load remote tokenizer ({e}); falling back to standard LlamaTokenizerFast.")
        from transformers import LlamaTokenizerFast
        tokenizer = LlamaTokenizerFast.from_pretrained("hf-internal-testing/llama-tokenizer")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.bos_token or "<|pad|>"

    # 2. Build Datasets and DataLoaders
    train_dataset = VerifiedTrajectoryDataset(train_data_dir)
    dev_dataset = VerifiedTrajectoryDataset(dev_data_dir)

    collate_fn = HybridCollateFn(
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_len,
        head_len=256,
        tail_len=768,
        rubric_prompt=RUBRIC_PROMPT,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.micro_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=False,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.micro_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        drop_last=False,
    )

    # 3. Instantiate HybridRiskModel (v2)
    logger.info(
        f"Instantiating HybridRiskModel v2 (LoRA r=16, alpha=32, "
        f"targets={DEFAULT_TARGET_MODULES}, device_map={device_map}, 4bit={args.load_in_4bit})..."
    )
    torch_dtype = torch.float16 if has_cuda else torch.float32

    model = HybridRiskModel(
        model_name_or_path=args.model_name_or_path,
        gnn_in_features=16,
        gnn_hidden_dim=64,
        gnn_out_features=128,
        symbolic_dim=7,
        num_classes=5,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=DEFAULT_TARGET_MODULES,
        torch_dtype=torch_dtype,
        load_pretrained=True,
        device_map=device_map,
        load_in_4bit=args.load_in_4bit,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        hf_token=args.hf_token,
    )

    # If LLM is sharded via device_map, move GCN, fusion MLP & CORAL head to cuda:0
    if device_map is not None:
        model.gcn.to(head_device)
        model.fusion_mlp.to(head_device)
        model.coral_head.to(head_device)
    else:
        model.to(head_device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Model Parameters: {total_params:,} total | {trainable_params:,} trainable "
        f"({100 * trainable_params / total_params:.2f}% active)"
    )

    # 4. Optimizer, Scaler, and MAE metric
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda") if has_cuda else None
    mae_criterion = nn.L1Loss()

    best_val_mae = float("inf")
    training_manifest = {
        "task": "SemEval 2027 Task 10 (AgentRisk) - Phase 3 Training (v2)",
        "model_name_or_path": args.model_name_or_path,
        "data_dir": str(data_dir),
        "output_dir": str(output_dir),
        "lora_rank": 16,
        "lora_alpha": 32,
        "target_modules": list(DEFAULT_TARGET_MODULES),
        "lora_dropout": 0.05,
        "loss": "coral_loss",
        "truncation": f"middle (head=256, tail=768, max_seq_len={args.max_seq_len})",
        "symbolic_dim": 7,
        "micro_batch_size": args.micro_batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_batch_size": args.micro_batch_size * args.grad_accum_steps,
        "device_map": str(device_map),
        "load_in_4bit": args.load_in_4bit,
        "history": [],
    }

    total_epochs = 1 if args.dry_run else args.epochs
    max_steps = 2 if args.dry_run else None
    logger.info(f"Starting v2 CORAL Training for {total_epochs} epoch(s)...")

    for epoch in range(1, total_epochs + 1):
        epoch_start = time.time()

        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            head_device=head_device,
            grad_accum_steps=args.grad_accum_steps,
            scaler=scaler,
            epoch=epoch,
            max_steps=max_steps,
        )

        val_mae, _val_records = evaluate(
            model=model,
            dataloader=dev_loader,
            mae_criterion=mae_criterion,
            head_device=head_device,
            max_steps=max_steps,
        )

        epoch_time = time.time() - epoch_start
        logger.info(
            f"Epoch [{epoch}/{total_epochs}] Finished in {epoch_time:.1f}s | "
            f"Train CORAL Loss: {train_loss:.4f} | Dev MAE: {val_mae:.4f}"
        )

        is_best = val_mae < best_val_mae
        if is_best:
            best_val_mae = val_mae
            logger.info(
                f"[*] New best Dev MAE ({best_val_mae:.4f})! Saving adapters & heads to {output_dir}..."
            )
            model.save_adapters(output_dir)

        epoch_summary = {
            "epoch": epoch,
            "train_coral_loss": round(train_loss, 4),
            "dev_mae": round(val_mae, 4),
            "is_best": is_best,
            "epoch_duration_seconds": round(epoch_time, 2),
        }
        training_manifest["history"].append(epoch_summary)

        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()

    training_manifest["best_val_mae"] = round(best_val_mae, 4)
    manifest_path = output_dir / "training_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(training_manifest, f, indent=2)

    logger.info("=" * 65)
    logger.info("Phase 3 (v2) CORAL Training Complete!")
    logger.info(f"Best Validation MAE : {best_val_mae:.4f}")
    logger.info(f"Adapters Saved To   : {output_dir}")
    logger.info(f"Training Manifest   : {manifest_path.name}")
    logger.info("=" * 65)


if __name__ == "__main__":
    run_training()
