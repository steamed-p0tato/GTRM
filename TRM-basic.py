import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from transformers import AutoTokenizer
from torch.utils.checkpoint import checkpoint

@dataclass
class SamsungTRMConfig:
    hidden_size: int = 512
    num_layers: int = 2          # Samsung TRM uses only 2 layers in the core
    num_heads: int = 8
    intermediate_size: int = 1024
    max_seq_length: int = 256
    
    # Recursive Params
    total_loops: int = 21        # 21 "Thinking" passes
    z_h_interval: int = 7        # Update the stable hypothesis every 7 passes
    
    tokenizer_name: str = "HuggingFaceTB/SmolLM-135M"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

class TransformerCore(nn.Module):
    """The tiny 2-layer engine that is reused recursively."""
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=cfg.hidden_size,
                nhead=cfg.num_heads,
                dim_feedforward=cfg.intermediate_size,
                activation=F.silu,
                batch_first=True,
                norm_first=True
            ) for _ in range(cfg.num_layers)
        ])
        self.norm = RMSNorm(cfg.hidden_size)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, src_mask=mask)
        return self.norm(x)

class SamsungTRM(nn.Module):
    def __init__(self, cfg, vocab_size):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(vocab_size, cfg.hidden_size)
        
        # Core 2-layer Transformer
        self.core = TransformerCore(cfg)
        
        # Initial learned 'thought' states
        self.z_l_init = nn.Parameter(torch.randn(1, 1, cfg.hidden_size) * 0.02)
        self.z_h_init = nn.Parameter(torch.randn(1, 1, cfg.hidden_size) * 0.02)
        
        self.output_head = nn.Linear(cfg.hidden_size, vocab_size, bias=False)
        self.output_head.weight = self.tok_emb.weight # Weight Tying

    def forward(self, ids, labels=None):
        B, L = ids.shape
        x = self.tok_emb(ids)
        
        # Initialize Dual Latents
        z_l = self.z_l_init.expand(B, L, -1)
        z_h = self.z_h_init.expand(B, L, -1)
        
        mask = torch.triu(torch.full((L, L), float("-inf"), device=ids.device), 1)
        
        # Track outputs for Deep Supervision
        intermediate_logits = []

        # The Recursive Loop (Thinking 21 times)
        for i in range(1, self.cfg.total_loops + 1):
            # Update Low-level workspace (z_l) based on current state
            # Using gradient checkpointing to keep memory usage low across 21 loops
            combined_input = x + z_l + z_h
            z_l = checkpoint(self.core, combined_input, mask, use_reentrant=False)
            
            # Every 7 steps, update the High-level stable hypothesis (z_h)
            if i % self.cfg.z_h_interval == 0:
                z_h = z_l
                intermediate_logits.append(self.output_head(z_h))

        # Final prediction is from the last hypothesis state
        logits = intermediate_logits[-1]
        
        loss = None
        if labels is not None:
            # Deep Supervision: Calculate cross-entropy at every z_h update
            # This forces the model to refine the answer rather than waiting for the end
            losses = [F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.size(-1)), 
                                     labels[:, 1:].reshape(-1), 
                                     ignore_index=-100) for lg in intermediate_logits]
            loss = sum(losses) / len(losses) # Average loss across all 'thinking' checkpoints

        return logits, loss

# --- Parameters & Size ---
cfg = SamsungTRMConfig()
tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_name)
model = SamsungTRM(cfg, len(tokenizer)).to(cfg.device)

total_params = sum(p.numel() for p in model.parameters())
print(f"[*] Samsung TRM Parameters: {total_params / 1e6:.2f} M")
print(f"[*] Thinking Loops: {cfg.total_loops} passes through {cfg.num_layers} layers.")
