# Core/Attention/gdn_attention.py — GDN+MHA v1
"""
GatedDeltaNet sans Naylis Graph Bias — GDN+MHA Attention

Dérivé de GNT/Core/Attention/gdn_attention.py
Seuls changements vs GNT :
  - Suppression de rel_q_proj, rel_k_proj, graph_scale
  - k_tilde = F.normalize(k, dim=-1)   (pas de R_k)
  - q_tilde = q                         (pas de R_q)
Tout le reste (FLA, Python scan, gates, ShortConv1d) est identique.

BACKEND (priorité) :
  1. chunk_gated_delta_rule FLA 0.4.2 — correct + rapide
  2. Scan Python — correct, lent, fallback si FLA absent.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

# ── Détection FLA ──────────────────────────────────────────────────────────────
_HAS_FLA_GATED = False
_HAS_FLA_DELTA = False

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_gated_rule
    _HAS_FLA_GATED = True
    print('  ⚡ FLA chunk_gated_delta_rule : OK  (backend correct)')
except ImportError:
    print('  ⚠️  FLA chunk_gated_delta_rule non disponible')

if not _HAS_FLA_GATED:
    try:
        from fla.ops.delta_rule import chunk_delta_rule as _fla_delta_rule
        _HAS_FLA_DELTA = True
        print('  ⚠️  FLA chunk_delta_rule disponible — alpha encodé approximativement')
    except ImportError:
        print('  ⚠️  FLA non disponible — fallback Python (correct, plus lent)')

if _HAS_FLA_GATED:
    _BACKEND = 'fla_gated'
elif _HAS_FLA_DELTA:
    _BACKEND = 'fla_delta_approx'
else:
    _BACKEND = 'python'

FORCE_PYTHON_SCAN = not _HAS_FLA_GATED


# ── RMSNorm ───────────────────────────────────────────────────────────────────
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps    = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


# ── Short Conv1D (dépconv causale) ─────────────────────────────────────────────
class ShortConv1d(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.conv = nn.Conv1d(
            dim, dim,
            kernel_size = kernel_size,
            padding     = kernel_size - 1,
            groups      = dim,
            bias        = False,
        )
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape[0], x.shape[1], x.shape[2]
        x = x.transpose(1, 2)
        x = self.conv(x)[:, :, :S]
        return x.transpose(1, 2)


# ── GDN State Cache ───────────────────────────────────────────────────────────
class GDNState:
    def __init__(self, S: torch.Tensor):
        self.S = S   # [B, H, d, d]

    def clone(self) -> 'GDNState':
        return GDNState(self.S.clone())


# ── Fallback Python CORRECT (chunk_size=256) ──────────────────────────────────
def _python_chunk_scan(
    k_tilde   : torch.Tensor,
    v         : torch.Tensor,
    q_tilde   : torch.Tensor,
    beta      : torch.Tensor,
    alpha     : torch.Tensor,
    mem_init  : torch.Tensor,
    chunk_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Scan séquentiel CORRECT de la Gated Delta Rule.
    Règle : S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) ⊗ k_t
    """
    B, H, S, d = k_tilde.shape
    mem = mem_init.clone()
    out_chunks = []

    for start in range(0, S, chunk_size):
        end   = min(start + chunk_size, S)
        T     = end - start
        kt    = k_tilde[:, :, start:end, :]
        vt    = v      [:, :, start:end, :]
        qt    = q_tilde[:, :, start:end, :]
        at    = alpha  [:, :, start:end]
        bt    = beta   [:, :, start:end]

        chunk_out = torch.zeros(B, H, T, d, device=k_tilde.device, dtype=k_tilde.dtype)

        for t in range(T):
            retrieved = torch.einsum('bhij,bhj->bhi', mem, kt[:, :, t, :])
            delta     = vt[:, :, t, :] - retrieved
            outer     = torch.einsum('bhi,bhj->bhij', delta, kt[:, :, t, :])
            a = at[:, :, t].unsqueeze(-1).unsqueeze(-1)
            b = bt[:, :, t].unsqueeze(-1).unsqueeze(-1)
            mem = a * mem + b * outer
            chunk_out[:, :, t, :] = torch.einsum('bhij,bhj->bhi', mem, qt[:, :, t, :])

        out_chunks.append(chunk_out)
        mem = mem.detach()

    return torch.cat(out_chunks, dim=2), mem


# ── FLA Gated wrapper (CORRECT — FLA 0.4.2) ───────────────────────────────────
def _fla_gated_chunk_scan(
    k_tilde   : torch.Tensor,
    v         : torch.Tensor,
    q_tilde   : torch.Tensor,
    beta      : torch.Tensor,
    alpha     : torch.Tensor,
    mem_init  : torch.Tensor,
    chunk_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_dtype    = q_tilde.dtype
    scale         = math.sqrt(q_tilde.shape[-1])
    alpha_clamped = alpha.clamp(min=1e-4, max=1.0 - 1e-4)
    g             = torch.log(alpha_clamped)

    q  = (q_tilde * scale).to(torch.bfloat16).permute(0, 2, 1, 3).contiguous()
    k  = k_tilde.to(torch.bfloat16).permute(0, 2, 1, 3).contiguous()
    v_ = v.to(torch.bfloat16).permute(0, 2, 1, 3).contiguous()
    g_ = g.to(torch.bfloat16).permute(0, 2, 1).contiguous()
    b  = beta.to(torch.bfloat16).permute(0, 2, 1).contiguous()
    h0 = mem_init.to(torch.bfloat16).contiguous()

    out, mem_final = _fla_gated_rule(
        q                       = q,
        k                       = k,
        v                       = v_,
        g                       = g_,
        beta                    = b,
        initial_state           = h0,
        output_final_state      = True,
        use_qk_l2norm_in_kernel = False,
    )
    out = out.permute(0, 2, 1, 3)
    return out.to(orig_dtype), mem_final.to(orig_dtype)


# ── Dispatch principal ─────────────────────────────────────────────────────────
def _delta_rule_scan(
    k_tilde    : torch.Tensor,
    v          : torch.Tensor,
    q_tilde    : torch.Tensor,
    beta       : torch.Tensor,
    alpha      : torch.Tensor,
    mem_init   : torch.Tensor,
    chunk_size : int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not FORCE_PYTHON_SCAN and _HAS_FLA_GATED and k_tilde.is_cuda:
        try:
            return _fla_gated_chunk_scan(k_tilde, v, q_tilde, beta, alpha, mem_init, chunk_size)
        except Exception as e:
            print(f'  ⚠️  FLA gated kernel error : {e} — fallback Python')
    return _python_chunk_scan(k_tilde, v, q_tilde, beta, alpha, mem_init, chunk_size)


# ── GDNAttention — sans Naylis ────────────────────────────────────────────────
class GDNAttention(nn.Module):
    """
    GatedDeltaNet pur — sans graph bias Naylis.
    k_tilde = F.normalize(k, dim=-1)
    q_tilde = q
    Tout le reste est identique à GDNNaylisAttention du GNT.
    """

    def __init__(
        self,
        embed_dim   : int,
        num_heads   : int,
        n_kv_heads  : Optional[int] = None,
        dropout     : float = 0.0,
        use_qk_norm : bool  = True,
        conv_kernel : int   = 4,
        use_rope    : bool  = False,
        chunk_size  : int   = 256,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0

        self.embed_dim  = embed_dim
        self.num_heads  = num_heads
        self.head_dim   = embed_dim // num_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads is not None else num_heads
        self.chunk_size = chunk_size

        assert num_heads % self.n_kv_heads == 0
        self.kv_dim = self.n_kv_heads * self.head_dim

        self.q_proj   = nn.Linear(embed_dim, embed_dim,   bias=False)
        self.k_proj   = nn.Linear(embed_dim, self.kv_dim, bias=False)
        self.v_proj   = nn.Linear(embed_dim, self.kv_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim,   bias=False)

        self.q_conv = ShortConv1d(embed_dim,   conv_kernel)
        self.k_conv = ShortConv1d(self.kv_dim, conv_kernel)
        self.v_conv = ShortConv1d(self.kv_dim, conv_kernel)

        # Forget gate α : bias +2.0 → sigmoid(2) ≈ 0.88 au step 0
        self.forget_gate = nn.Linear(embed_dim, num_heads, bias=True)
        # Learn gate β  : bias  0.0 → sigmoid(0) = 0.5 au step 0
        self.learn_gate  = nn.Linear(embed_dim, num_heads, bias=True)
        nn.init.constant_(self.forget_gate.bias, 2.0)
        nn.init.constant_(self.learn_gate.bias,  0.0)

        if use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        else:
            self.q_norm = self.k_norm = None

        self.o_norm  = RMSNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def _expand_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_kv_heads == self.num_heads:
            return x
        ratio = self.num_heads // self.n_kv_heads
        return x.repeat_interleave(ratio, dim=1)

    def forward(
        self,
        x         : torch.Tensor,
        state     : Optional[GDNState] = None,
        use_cache : bool = False,
    ) -> Tuple[torch.Tensor, Optional[GDNState]]:

        B, S, D = x.shape
        H, d    = self.num_heads, self.head_dim

        # ── Projections + Short Conv ──────────────────────────────────────────
        q = self.q_conv(self.q_proj(x))
        k = self.k_conv(self.k_proj(x))
        v = self.v_conv(self.v_proj(x))

        q = q.view(B, S, H,               d).permute(0, 2, 1, 3)
        k = k.view(B, S, self.n_kv_heads, d).permute(0, 2, 1, 3)
        v = v.view(B, S, self.n_kv_heads, d).permute(0, 2, 1, 3)

        k = self._expand_kv(k)
        v = self._expand_kv(v)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # ── Pas de Naylis : k_tilde = L2-norm(k), q_tilde = q ────────────────
        k_tilde = F.normalize(k, dim=-1)
        q_tilde = q

        # ── Gates [B,S,H] → [B,H,S] ──────────────────────────────────────────
        alpha = torch.sigmoid(self.forget_gate(x)).permute(0, 2, 1)
        beta  = torch.sigmoid(self.learn_gate(x)).permute(0, 2, 1)

        # ── État mémoire initial ──────────────────────────────────────────────
        mem_init = (
            state.S.to(x.dtype) if state is not None
            else torch.zeros(B, H, d, d, device=x.device, dtype=x.dtype)
        )

        # ── Gated Delta Rule scan ─────────────────────────────────────────────
        out, mem_final = _delta_rule_scan(
            k_tilde    = k_tilde,
            v          = v,
            q_tilde    = q_tilde,
            beta       = beta,
            alpha      = alpha,
            mem_init   = mem_init,
            chunk_size = self.chunk_size,
        )

        # ── Reshape + projection ──────────────────────────────────────────────
        out = out.permute(0, 2, 1, 3).contiguous().view(B, S, D)
        out = self.o_norm(out)
        out = self.out_proj(out)
        out = self.dropout(out)

        new_state = GDNState(mem_final) if use_cache else None
        return out, new_state