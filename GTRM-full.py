import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from transformers import AutoTokenizer
from torch.utils.checkpoint import checkpoint
import math

@dataclass
class SamsungTRMConfig:
    hidden_size: int = 512
    num_layers: int = 2
    num_heads: int = 8
    intermediate_size: int = 1024
    max_seq_length: int = 256
    
    # Recursive Params
    min_loops: int = 3           # Start small during training
    max_loops: int = 21          # Max thinking passes
    z_h_schedule: list = None    # Multi-scale updates
    
    # Adaptive Computation
    use_adaptive_loops: bool = True
    halt_threshold: float = 0.95
    
    # Training
    use_curriculum: bool = True
    confidence_weighted_loss: bool = True
    aux_loss_weight: float = 0.2
    
    tokenizer_name: str = "HuggingFaceTB/SmolLM-135M"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    def __post_init__(self):
        if self.z_h_schedule is None:
            # Multi-scale: exponential schedule
            self.z_h_schedule = [1, 2, 4, 7, 11, 16, 21]


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
    
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class RotaryEmbedding(nn.Module):
    """RoPE positional embeddings"""
    def __init__(self, dim, max_seq_len=2048, base=10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_seq_len = max_seq_len
        
    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos()[None, :, :], emb.sin()[None, :, :]


def apply_rotary_pos_emb(q, k, cos, sin):
    """Apply RoPE to query and key tensors"""
    def rotate_half(x):
        x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
        return torch.cat((-x2, x1), dim=-1)
    
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class RoPEAttention(nn.Module):
    """Multi-head attention with RoPE"""
    def __init__(self, hidden_size, num_heads, max_seq_len=2048):
        super().__init__()
        assert hidden_size % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.hidden_size = hidden_size
        
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len)
        
    def forward(self, x, mask=None):
        B, L, _ = x.shape
        
        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE
        cos, sin = self.rope(L, x.device)
        cos = cos[:, :, :self.head_dim]
        sin = sin[:, :, :self.head_dim]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        
        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            attn = attn + mask
        attn = F.softmax(attn, dim=-1)
        
        out = (attn @ v).transpose(1, 2).contiguous().view(B, L, self.hidden_size)
        return self.o_proj(out)


class GatedUpdate(nn.Module):
    """Gated residual updates to prevent saturation"""
    def __init__(self, hidden_size):
        super().__init__()
        self.gate = nn.Linear(hidden_size * 2, hidden_size)
        
    def forward(self, prev, new):
        g = torch.sigmoid(self.gate(torch.cat([prev, new], dim=-1)))
        return g * new + (1 - g) * prev


class TransformerBlock(nn.Module):
    """Single transformer block with RoPE"""
    def __init__(self, cfg):
        super().__init__()
        self.attn = RoPEAttention(cfg.hidden_size, cfg.num_heads, cfg.max_seq_length)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.intermediate_size),
            nn.SiLU(),
            nn.Linear(cfg.intermediate_size, cfg.hidden_size)
        )
        self.norm1 = RMSNorm(cfg.hidden_size)
        self.norm2 = RMSNorm(cfg.hidden_size)
        
    def forward(self, x, mask):
        x = x + self.attn(self.norm1(x), mask)
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerCore(nn.Module):
    """The tiny 2-layer engine that is reused recursively"""
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(cfg) for _ in range(cfg.num_layers)
        ])
        self.norm = RMSNorm(cfg.hidden_size)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class AdaptiveHalting(nn.Module):
    """Decides when to stop thinking"""
    def __init__(self, hidden_size, threshold=0.95):
        super().__init__()
        self.halt_predictor = nn.Linear(hidden_size, 1)
        self.threshold = threshold
        
    def should_stop(self, z_l):
        # Predict halting probability per token
        halt_prob = torch.sigmoid(self.halt_predictor(z_l))
        # Stop if average confidence across sequence is high enough
        return (halt_prob.mean() > self.threshold).item()


class MemoryBank(nn.Module):
    """Cross-attention to previous hypotheses"""
    def __init__(self, cfg):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            cfg.hidden_size, 
            cfg.num_heads, 
            batch_first=True,
            dropout=0.0
        )
        self.norm = RMSNorm(cfg.hidden_size)
    
    def forward(self, current, memory):
        """
        current: (B, L, H) - current hypothesis
        memory: (B, M, L, H) - stack of previous hypotheses
        """
        B, L, H = current.shape
        M = memory.shape[1]
        
        # Flatten memory: (B, M*L, H)
        memory_flat = memory.reshape(B, M * L, H)
        
        # Cross-attend to all previous thoughts
        out, _ = self.cross_attn(
            self.norm(current), 
            memory_flat, 
            memory_flat
        )
        return current + out


class SamsungTRM(nn.Module):
    def __init__(self, cfg, vocab_size):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(vocab_size, cfg.hidden_size)
        
        # Core 2-layer Transformer with RoPE
        self.core = TransformerCore(cfg)
        
        # Initial learned 'thought' states
        self.z_l_init = nn.Parameter(torch.randn(1, 1, cfg.hidden_size) * 0.02)
        self.z_h_init = nn.Parameter(torch.randn(1, 1, cfg.hidden_size) * 0.02)
        
        # Gated updates for smooth transitions
        self.z_l_gate = GatedUpdate(cfg.hidden_size)
        self.z_h_gate = GatedUpdate(cfg.hidden_size)
        
        # Memory bank for cross-loop attention
        self.memory_bank = MemoryBank(cfg)
        
        # Adaptive halting
        if cfg.use_adaptive_loops:
            self.adaptive_halt = AdaptiveHalting(cfg.hidden_size, cfg.halt_threshold)
        
        # Output heads
        self.output_head = nn.Linear(cfg.hidden_size, vocab_size, bias=False)
        self.aux_head = nn.Linear(cfg.hidden_size, vocab_size, bias=False)
        
        # Weight Tying
        self.output_head.weight = self.tok_emb.weight
        
        # Track training progress for curriculum learning
        self.current_epoch = 0
        self.total_epochs = 100  # Will be set externally

    def get_num_loops(self):
        """Curriculum learning: gradually increase loop count"""
        if not self.cfg.use_curriculum or not self.training:
            return self.cfg.max_loops
        
        progress = min(1.0, self.current_epoch / max(1, self.total_epochs))
        num_loops = int(self.cfg.min_loops + 
                       (self.cfg.max_loops - self.cfg.min_loops) * progress)
        return num_loops

    def forward(self, ids, labels=None):
        B, L = ids.shape
        x = self.tok_emb(ids)
        x_residual = x.clone()  # Keep original embedding as anchor
        
        # Initialize Dual Latents
        z_l = self.z_l_init.expand(B, L, -1)
        z_h = self.z_h_init.expand(B, L, -1)
        
        # Causal mask
        mask = torch.triu(torch.full((L, L), float("-inf"), device=ids.device), 1)
        
        # Track outputs for Deep Supervision
        intermediate_logits = []
        aux_logits = []
        memory_states = []
        
        # Determine number of loops
        num_loops = self.get_num_loops()
        actual_loops = 0
        
        # The Recursive Loop (Thinking up to max_loops times)
        for i in range(1, num_loops + 1):
            actual_loops = i
            
            # Combine input embedding + current thoughts + stable hypothesis
            combined_input = x_residual + z_l + z_h
            
            # Update Low-level workspace (z_l) with gradient checkpointing
            if self.training and i < num_loops:  # Don't checkpoint last iteration
                z_l_new = checkpoint(
                    self.core, 
                    combined_input, 
                    mask, 
                    use_reentrant=False
                )
            else:
                z_l_new = self.core(combined_input, mask)
            
            # Gated update instead of direct replacement
            z_l = self.z_l_gate(z_l, z_l_new)
            
            # Auxiliary predictions from z_l (more frequent for regularization)
            if i % 3 == 0:
                aux_logits.append(self.aux_head(z_l))
            
            # Update High-level stable hypothesis at scheduled intervals
            if i in self.cfg.z_h_schedule and i <= num_loops:
                z_h_candidate = z_l
                
                # Apply memory bank if we have previous hypotheses
                if len(memory_states) > 0:
                    memory_tensor = torch.stack(memory_states, dim=1)  # (B, M, L, H)
                    z_h_candidate = self.memory_bank(z_h_candidate, memory_tensor)
                
                # Gated update for z_h
                z_h = self.z_h_gate(z_h, z_h_candidate)
                
                # Store in memory
                memory_states.append(z_h.clone())
                
                # Main prediction
                intermediate_logits.append(self.output_head(z_h))
            
            # Adaptive halting (only during inference)
            if not self.training and self.cfg.use_adaptive_loops and i >= self.cfg.min_loops:
                if self.adaptive_halt.should_stop(z_l):
                    break

        # Final prediction is from the last hypothesis state
        logits = intermediate_logits[-1] if intermediate_logits else self.output_head(z_h)
        
        loss = None
        if labels is not None:
            # Main loss: Deep Supervision with confidence weighting
            losses = []
            weights = []
            
            for idx, lg in enumerate(intermediate_logits):
                step_loss = F.cross_entropy(
                    lg[:, :-1, :].reshape(-1, lg.size(-1)), 
                    labels[:, 1:].reshape(-1), 
                    ignore_index=-100
                )
                
                if self.cfg.confidence_weighted_loss:
                    # Weight later predictions more (they should be better)
                    weight = (idx + 1) / len(intermediate_logits)
                else:
                    weight = 1.0
                
                losses.append(step_loss * weight)
                weights.append(weight)
            
            main_loss = sum(losses) / sum(weights) if losses else 0
            
            # Auxiliary loss from z_l predictions
            aux_loss = 0
            if aux_logits:
                for lg in aux_logits:
                    aux_loss += F.cross_entropy(
                        lg[:, :-1, :].reshape(-1, lg.size(-1)),
                        labels[:, 1:].reshape(-1),
                        ignore_index=-100
                    )
                aux_loss = aux_loss / len(aux_logits)
            
            # Combined loss
            loss = main_loss + self.cfg.aux_loss_weight * aux_loss
            
        return {
            'logits': logits,
            'loss': loss,
            'num_loops': actual_loops,
            'num_hypotheses': len(intermediate_logits)
        }


def count_parameters(model):
    """Count trainable parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# --- Setup & Demo ---
if __name__ == "__main__":
    cfg = SamsungTRMConfig()
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_name)
    
    # Add pad token if missing
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = SamsungTRM(cfg, len(tokenizer)).to(cfg.device)
    
    total_params, trainable_params = count_parameters(model)
    print(f"╔══════════════════════════════════════════════════╗")
    print(f"║          Samsung TRM - Enhanced Edition          ║")
    print(f"╠══════════════════════════════════════════════════╣")
    print(f"║ Total Parameters:     {total_params/1e6:>6.2f} M                 ║")
    print(f"║ Trainable Parameters: {trainable_params/1e6:>6.2f} M                 ║")
    print(f"║ Core Layers:          {cfg.num_layers:<2}                           ║")
    print(f"║ Thinking Loops:       {cfg.min_loops}-{cfg.max_loops} (curriculum)           ║")
    print(f"║ Update Schedule:      {cfg.z_h_schedule}       ║")
    print(f"║ Adaptive Halting:     {'✓' if cfg.use_adaptive_loops else '✗'}                          ║")
    print(f"╚══════════════════════════════════════════════════╝")
    
    # Test forward pass
    print("\n[*] Testing forward pass...")
    test_text = "The quick brown fox jumps over the lazy dog"
    inputs = tokenizer(test_text, return_tensors="pt", padding=True, truncation=True)
    input_ids = inputs['input_ids'].to(cfg.device)
    
    model.eval()
    with torch.no_grad():
        output = model(input_ids)
    
    print(f"[✓] Input shape: {input_ids.shape}")
    print(f"[✓] Output logits shape: {output['logits'].shape}")
    print(f"[✓] Number of loops executed: {output['num_loops']}")
    print(f"[✓] Number of hypotheses generated: {output['num_hypotheses']}")
    
    # Test training step
    print("\n[*] Testing training step...")
    model.train()
    labels = input_ids.clone()
    
    output = model(input_ids, labels=labels)
    loss = output['loss']
    
    print(f"[✓] Loss: {loss.item():.4f}")
    print(f"[✓] Backward pass...")
    loss.backward()
    print(f"[✓] Training step successful!")
    
    # Memory usage
    if torch.cuda.is_available():
        memory_allocated = torch.cuda.memory_allocated() / 1e9
        memory_reserved = torch.cuda.memory_reserved() / 1e9
        print(f"\n[*] GPU Memory: {memory_allocated:.2f} GB allocated, {memory_reserved:.2f} GB reserved")
    
    print("\n" + "="*50)
    print("✨ All improvements implemented:")
    print("  ✓ RoPE positional embeddings")
    print("  ✓ Adaptive loop termination")
    print("  ✓ Gated residual updates")
    print("  ✓ Multi-scale hypothesis schedule")
    print("  ✓ Memory bank (cross-loop attention)")
    print("  ✓ Curriculum learning")
    print("  ✓ Confidence-weighted loss")
    print("  ✓ Auxiliary predictions")
    print("  ✓ Gradient checkpointing")
    print("  ✓ Residual connections to input")
    print("="*50)
