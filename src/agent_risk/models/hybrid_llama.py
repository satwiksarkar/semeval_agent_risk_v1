"""
hybrid_llama.py
HybridRiskModel (v2): Fuses QLoRA-adapted Llama-3.1-8B-Instruct representations,
VanillaGCN DAG structural embeddings, and a 7-dim rubric-aligned symbolic risk vector
through a LayerNorm MLP + CORAL ordinal classification head.

SemEval 2027 Task 10 (AgentRisk) - Phase 3 (v2)
Uses LoRA (r=16, alpha=32, q/k/v/o_proj) with optional 4-bit QLoRA and gradient checkpointing.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
from coral_pytorch.layers import CoralLayer
from transformers import AutoModel, AutoConfig, PretrainedConfig
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    TaskType,
    prepare_model_for_kbit_training,
)

from agent_risk.models.gnn_encoder import VanillaGCN

DEFAULT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


class HybridRiskModel(nn.Module):
    """
    Parallel hybrid ordinal architecture (v2):
    1. Llama-3.1-8B-Instruct processes trajectory text -> last non-padding token embedding.
    2. VanillaGCN processes the topological adjacency matrix -> graph embedding.
    3. 7-dim symbolic risk vector S captures rubric & structural safety cues.
    4. Fused [h_text; h_graph; S] passes through fusion MLP -> CoralLayer(128, num_classes=5).
    5. Returns (logits [B, 4], y_pred [B]) with y_pred strictly bounded in [1.0, 5.0].
    """

    def __init__(
        self,
        model_name_or_path: str = "meta-llama/Llama-3.1-8B-Instruct",
        base_model: Optional[nn.Module] = None,
        config: Optional[PretrainedConfig] = None,
        gnn_in_features: int = 16,
        gnn_hidden_dim: int = 64,
        gnn_out_features: int = 128,
        symbolic_dim: int = 7,
        num_classes: int = 5,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        target_modules: Optional[List[str]] = None,
        torch_dtype: torch.dtype = torch.float16,
        load_pretrained: bool = True,
        device_map: Optional[Union[str, Dict[str, Any]]] = None,
        load_in_4bit: bool = False,
        gradient_checkpointing: bool = False,
        hf_token: Optional[str] = None,
        adapter_dir: Optional[Union[str, Path]] = None,
    ):
        super().__init__()
        self.model_name_or_path = model_name_or_path
        self.gnn_out_features = gnn_out_features
        self.symbolic_dim = symbolic_dim
        self.num_classes = num_classes
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.is_sharded = device_map is not None

        if target_modules is None:
            target_modules = list(DEFAULT_TARGET_MODULES)
        self.target_modules = list(target_modules)

        # 1. Base LLM Backbone
        if base_model is not None:
            raw_llm = base_model
            llm_hidden_size = getattr(raw_llm.config, "hidden_size", 4096)
        elif config is not None:
            raw_llm = AutoModel.from_config(config)
            llm_hidden_size = config.hidden_size
        elif load_pretrained:
            load_kwargs: Dict[str, Any] = {
                "torch_dtype": torch_dtype,
                "low_cpu_mem_usage": True,
                "trust_remote_code": True,
            }
            if device_map is not None:
                load_kwargs["device_map"] = device_map
            if hf_token is not None:
                load_kwargs["token"] = hf_token

            if load_in_4bit:
                from transformers import BitsAndBytesConfig
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch_dtype,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )

            raw_llm = AutoModel.from_pretrained(model_name_or_path, **load_kwargs)
            llm_hidden_size = raw_llm.config.hidden_size

            if load_in_4bit and adapter_dir is None:
                raw_llm = prepare_model_for_kbit_training(
                    raw_llm, use_gradient_checkpointing=gradient_checkpointing
                )
        else:
            conf = AutoConfig.from_pretrained(
                model_name_or_path, trust_remote_code=True, token=hf_token
            )
            raw_llm = AutoModel.from_config(conf)
            llm_hidden_size = conf.hidden_size

        if gradient_checkpointing and not load_in_4bit and adapter_dir is None:
            if hasattr(raw_llm, "gradient_checkpointing_enable"):
                raw_llm.gradient_checkpointing_enable()
            if hasattr(raw_llm, "enable_input_require_grads"):
                raw_llm.enable_input_require_grads()

        self.llm_hidden_size = llm_hidden_size

        # 2. Apply or Load PEFT LoRA (r=16, alpha=32, q/k/v/o_proj)
        if adapter_dir is not None:
            self.llm = PeftModel.from_pretrained(raw_llm, str(adapter_dir), is_trainable=False)
        else:
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=self.target_modules,
                lora_dropout=lora_dropout,
                bias="none",
                task_type=TaskType.FEATURE_EXTRACTION,
            )
            self.llm = get_peft_model(raw_llm, lora_config)

            # Keep LoRA trainable weights in float32 for AMP GradScaler stability
            for param in self.llm.parameters():
                if param.requires_grad and param.dtype != torch.float32:
                    param.data = param.data.float()

        # 3. Vanilla GCN for Graph Topological Encoding (unchanged from v1)
        self.gcn = VanillaGCN(
            in_features=gnn_in_features,
            hidden_dim=gnn_hidden_dim,
            out_features=gnn_out_features,
        )

        # 4. Multimodal Fusion MLP + CORAL Ordinal Head
        fusion_dim = self.llm_hidden_size + self.gnn_out_features + self.symbolic_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
            nn.SiLU(),
        )
        self.coral_head = CoralLayer(size_in=128, num_classes=num_classes)

        # Load trained GCN, fusion MLP & CORAL head weights if loading from adapters
        if adapter_dir is not None:
            fusion_path = Path(adapter_dir) / "fusion_heads.pt"
            if fusion_path.exists():
                fusion_state = torch.load(fusion_path, map_location="cpu", weights_only=False)
                self.gcn.load_state_dict(fusion_state["gcn"])
                self.fusion_mlp.load_state_dict(fusion_state["fusion_mlp"])
                self.coral_head.load_state_dict(fusion_state["coral_head"])

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        adj_matrices: Union[torch.Tensor, List[torch.Tensor]],
        symbolic_vector: Optional[torch.Tensor] = None,
        risk_modifiers: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass fusing Llama 3.1 text features, GCN DAG features, and 7-dim symbolic vector.

        Args:
            input_ids: (B, SeqLen) token IDs.
            attention_mask: (B, SeqLen) attention mask (1 for real tokens, 0 for padding).
            adj_matrices: List of (N_i, N_i) adjacency tensors or (B, N, N) tensor.
            symbolic_vector: Optional (B, 7) float tensor of rubric-aligned symbolic flags.
            risk_modifiers: Unused legacy argument kept for call-site compatibility.

        Returns:
            Tuple (logits, y_pred):
                logits: (B, num_classes - 1) CORAL cumulative logits (shape [B, 4] for 5 classes).
                y_pred: (B,) expected ordinal severity = 1.0 + sum(sigmoid(logits), dim=1), in [1.0, 5.0].
        """
        del risk_modifiers  # Symbolic cues are fused via symbolic_vector into CORAL head

        # Align input_ids with the LLM's input embedding device (essential when device_map="auto")
        llm_input_device = self.llm.get_input_embeddings().weight.device
        input_ids = input_ids.to(llm_input_device)
        attention_mask = attention_mask.to(llm_input_device)

        # A. Llama 3.1 forward pass: extract last non-padding token embedding
        llm_outputs = self.llm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden_states = llm_outputs.last_hidden_state  # Shape: (B, SeqLen, llm_hidden_size)
        batch_size, seq_len = input_ids.shape
        positions = (
            torch.arange(seq_len, device=attention_mask.device)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
        last_token_indices = (positions * (attention_mask > 0).long()).max(dim=1).values
        batch_indices = torch.arange(batch_size, device=hidden_states.device)
        h_text = hidden_states[
            batch_indices, last_token_indices.to(hidden_states.device)
        ]  # Shape: (B, llm_hidden_size)

        # B. GCN forward pass: extract graph structural embedding
        gcn_device = next(self.gcn.parameters()).device
        if isinstance(adj_matrices, list):
            adj_on_dev = [adj.to(gcn_device) for adj in adj_matrices]
        else:
            adj_on_dev = adj_matrices.to(gcn_device)
        h_graph = self.gcn(adj_on_dev)  # Shape: (B, gnn_out_features)

        # Move embeddings and symbolic vector to the fusion head device and float32
        head_param = next(self.fusion_mlp.parameters())
        head_device = head_param.device
        h_text = h_text.to(device=head_device, dtype=torch.float32)
        h_graph = h_graph.to(device=head_device, dtype=torch.float32)

        if symbolic_vector is None:
            s_vec = torch.zeros(
                (batch_size, self.symbolic_dim), device=head_device, dtype=torch.float32
            )
        else:
            s_vec = symbolic_vector.to(device=head_device, dtype=torch.float32)
            if s_vec.dim() == 1:
                s_vec = s_vec.unsqueeze(0)
            if s_vec.shape != (batch_size, self.symbolic_dim):
                raise ValueError(
                    f"Expected symbolic_vector shape ({batch_size}, {self.symbolic_dim}), "
                    f"got {tuple(s_vec.shape)}"
                )

        # C. Fusion: concatenate text, graph, and 7-dim symbolic embeddings
        fused_features = torch.cat([h_text, h_graph, s_vec], dim=-1)  # (B, fusion_dim)

        # D. Fusion MLP -> CORAL Ordinal Layer
        fusion_hidden = self.fusion_mlp(fused_features)  # (B, 128)
        logits = self.coral_head(fusion_hidden)  # (B, 4)

        # E. Ordinal expected value strictly bounded in [1.0, 5.0]
        y_pred = 1.0 + torch.sum(torch.sigmoid(logits), dim=1)  # (B,)

        return logits, y_pred

    def save_adapters(self, save_directory: Union[str, Path]) -> None:
        """
        Saves the PEFT LoRA adapter weights and the non-LLM trainable heads
        (GCN, fusion MLP, and CORAL head) to save_directory.
        """
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)

        self.llm.save_pretrained(save_dir)

        fusion_state = {
            "gcn": self.gcn.state_dict(),
            "fusion_mlp": self.fusion_mlp.state_dict(),
            "coral_head": self.coral_head.state_dict(),
            "llm_hidden_size": self.llm_hidden_size,
            "gnn_in_features": self.gcn.in_features,
            "gnn_hidden_dim": self.gcn.hidden_dim,
            "gnn_out_features": self.gnn_out_features,
            "symbolic_dim": self.symbolic_dim,
            "num_classes": self.num_classes,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "target_modules": self.target_modules,
            "model_name_or_path": self.model_name_or_path,
        }
        torch.save(fusion_state, save_dir / "fusion_heads.pt")

    @classmethod
    def from_adapters(
        cls,
        adapter_dir: Union[str, Path],
        base_model: Optional[nn.Module] = None,
        config: Optional[PretrainedConfig] = None,
        torch_dtype: torch.dtype = torch.float16,
        device_map: Optional[Union[str, Dict[str, Any]]] = None,
        load_in_4bit: bool = False,
        hf_token: Optional[str] = None,
    ) -> "HybridRiskModel":
        """
        Reconstructs a trained HybridRiskModel from saved LoRA adapters and fusion_heads.pt.
        """
        adapter_path = Path(adapter_dir)
        fusion_path = adapter_path / "fusion_heads.pt"
        if not fusion_path.exists():
            raise FileNotFoundError(f"Missing fusion_heads.pt in {adapter_path}")

        fusion_state = torch.load(fusion_path, map_location="cpu", weights_only=False)
        model_name = fusion_state.get(
            "model_name_or_path", "meta-llama/Llama-3.1-8B-Instruct"
        )
        gnn_out = int(fusion_state.get("gnn_out_features", 128))
        gc1_weight = fusion_state["gcn"]["gc1.linear.weight"]
        gnn_hidden = int(fusion_state.get("gnn_hidden_dim", gc1_weight.shape[0]))
        gnn_in = int(fusion_state.get("gnn_in_features", gc1_weight.shape[1]))
        symbolic_dim = int(fusion_state.get("symbolic_dim", 7))
        num_classes = int(fusion_state.get("num_classes", 5))
        lora_r = int(fusion_state.get("lora_r", 16))
        lora_alpha = int(fusion_state.get("lora_alpha", 32))
        target_modules = fusion_state.get("target_modules", list(DEFAULT_TARGET_MODULES))

        instance = cls(
            model_name_or_path=model_name,
            base_model=base_model,
            config=config,
            gnn_in_features=gnn_in,
            gnn_hidden_dim=gnn_hidden,
            gnn_out_features=gnn_out,
            symbolic_dim=symbolic_dim,
            num_classes=num_classes,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            torch_dtype=torch_dtype,
            load_pretrained=(base_model is None and config is None),
            device_map=device_map,
            load_in_4bit=load_in_4bit,
            gradient_checkpointing=False,
            hf_token=hf_token,
            adapter_dir=adapter_path,
        )
        instance.eval()
        return instance
