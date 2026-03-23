# HessGpt.py - v7 — KV Cache + top_p
"""
HessGPT - Architecture Transformer moderne v7

NOUVEAUTÉS v7 :
  ✅ KV Cache en inférence
      - Prefill  : premier appel avec le prompt complet, cache initialisé
      - Decode   : appels suivants avec 1 token, cache concaténé
      - Mémoire  : cache stocke K/V non-répétés (n_kv_heads) pour économiser la RAM
      - Format   : List[KVCache] de longueur num_layers, chaque entry = (k, v)
      - Training : past_kv=None partout → comportement identique à v6

  ✅ top_p (nucleus sampling)
      - Appliqué après top_k si les deux sont fournis
      - Trie les probs, cumule, masque tout ce qui dépasse p
      - Compatible temperature=0 (greedy, top_p ignoré)

BUGS FIXÉS v6 (conservés) :
  - Masque causal pré-alloué à l'init (compatible torch.compile)
  - Source de vérité flash : blocks[0].attention.use_flash_attn
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, List, Tuple

from transformer_block import TransformerBlock
from attention import RMSNorm, KVCache


class HessGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim             = 768,
        num_heads             = 12,
        num_layers            = 12,
        max_seq_len           = 2048,
        dropout               = 0.1,
        use_rope              = True,
        use_swiglu            = True,
        n_kv_heads            = None,
        use_qk_norm           = False,
        use_flash_attn        = True,
    ):
        super().__init__()

        # ── Validation ───────────────────────────────────────────
        assert vocab_size > 0,         "vocab_size must be positive"
        assert embed_dim > 0,          "embed_dim must be positive"
        assert num_layers > 0,         "num_layers must be positive"
        assert max_seq_len > 0,        "max_seq_len must be positive"
        assert embed_dim % num_heads == 0, \
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"

        if n_kv_heads is not None:
            assert n_kv_heads > 0
            assert num_heads   % n_kv_heads == 0, \
                f"num_heads ({num_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
            assert embed_dim % n_kv_heads == 0, \
                f"embed_dim ({embed_dim}) must be divisible by n_kv_heads ({n_kv_heads})"


        # ── Attributs ────────────────────────────────────────────
        self.vocab_size            = vocab_size
        self.embed_dim             = embed_dim
        self.num_heads             = num_heads
        self.num_layers            = num_layers
        self.max_seq_len           = max_seq_len
        self.use_rope              = use_rope
        self.use_swiglu            = use_swiglu
        self.n_kv_heads            = n_kv_heads
        self.use_qk_norm           = use_qk_norm
        self.use_flash_attn        = use_flash_attn

        # ── Embeddings ───────────────────────────────────────────
        self.token_embeddings = nn.Embedding(vocab_size, embed_dim)

        self.dropout = nn.Dropout(dropout)

        # ── Transformer Blocks ───────────────────────────────────
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim, num_heads, dropout,
                use_rope              = use_rope,
                max_seq_len           = max_seq_len,
                use_swiglu            = use_swiglu,
                n_kv_heads            = n_kv_heads,
                use_qk_norm           = use_qk_norm,
                use_flash_attn        = use_flash_attn,

            )
            for _ in range(num_layers)
        ])

        # ── Final norm + head ────────────────────────────────────
        self.ln_final    = RMSNorm(embed_dim)
        self.output_head = nn.Linear(embed_dim, vocab_size, bias=False)

        # ── Init ─────────────────────────────────────────────────
        self.apply(self._init_weights)
        self.output_head.weight = self.token_embeddings.weight   # weight tying

    # ─────────────────────────────────────────────────────────────
    # Init
    # ─────────────────────────────────────────────────────────────
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            torch.nn.init.ones_(module.weight)

    # ─────────────────────────────────────────────────────────────
    # Forward
    # ─────────────────────────────────────────────────────────────
    def forward(
        self,
        input_ids    : torch.Tensor,
        targets      : Optional[torch.Tensor]    = None,
        pad_token_id : Optional[int]             = None,
        past_kv      : Optional[List[KVCache]]   = None,
        use_kv_cache : bool                      = False,
        # ── Sequence Packing ────────────────────────────────────
        cu_seqlens_q : Optional[torch.Tensor]    = None,
        cu_seqlens_k : Optional[torch.Tensor]    = None,
        max_seqlen_q : Optional[int]             = None,
        max_seqlen_k : Optional[int]             = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[KVCache]]]:
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # ── Embeddings ───────────────────────────────────────────
        x = self.dropout(self.token_embeddings(input_ids))
        # Cast bf16 si GPU et float32
        if x.device.type == 'cuda' and x.dtype == torch.float32:
            x = x.to(torch.bfloat16)

        # ── Masque causal ────────────────────────────────────────
        # SDPA/FA gèrent le masque causal en interne (is_causal=True)
        # Masque manuel seulement si ni SDPA ni FA dispo
        use_sdpa = (self.blocks[0].attention._sdpa_ok and cu_seqlens_q is None)
        use_fa   = (self.blocks[0].attention._fa_level >= 2 and cu_seqlens_q is None)
        mask = None
        if not use_sdpa and not use_fa and seq_len > 1:
            mask = torch.triu(
                torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1
            )

        # ── Transformer Blocks ───────────────────────────────────
        new_past_kv: Optional[List[KVCache]] = [] if use_kv_cache else None

        for i, block in enumerate(self.blocks):
            layer_past = past_kv[i] if past_kv is not None else None
            x, new_kv  = block(
                x,
                mask         = mask,
                past_kv      = layer_past,
                use_kv_cache = use_kv_cache,
                cu_seqlens_q = cu_seqlens_q,
                cu_seqlens_k = cu_seqlens_k,
                max_seqlen_q = max_seqlen_q,
                max_seqlen_k = max_seqlen_k,
            )
            if use_kv_cache:
                new_past_kv.append(new_kv)

        # ── Final norm + logits ──────────────────────────────────
        x      = self.ln_final(x)
        logits = self.output_head(x)

        # ── Loss ─────────────────────────────────────────────────
        loss = None
        if targets is not None:
            ignore_index = pad_token_id if pad_token_id is not None else -100
            loss = F.cross_entropy(
                logits.view(-1, self.vocab_size),
                targets.view(-1),
                ignore_index=ignore_index,
            )

        return logits, loss, new_past_kv

    # ─────────────────────────────────────────────────────────────
    # Génération autoregressive — KV Cache + top_k + top_p
    # ─────────────────────────────────────────────────────────────
    def generate(
        self,
        input_ids    : torch.Tensor,
        max_new_tokens: int   = 50,
        temperature  : float  = 1.0,
        top_k        : Optional[int]   = None,
        top_p        : Optional[float] = None,
        eos_token_id : Optional[int]   = None,
    ) -> torch.Tensor:
        """
        Génération autoregressive avec KV Cache, top_k et top_p.

        Stratégie KV Cache :
          1. Prefill  : forward sur le prompt complet → cache initialisé
          2. Decode   : forward sur 1 token à la fois → cache concaténé à chaque step

        Args:
            input_ids      : [batch, prompt_len]
            max_new_tokens : nombre maximum de tokens à générer
            temperature    : température (0.0 = greedy)
            top_k          : garde les k tokens les plus probables
            top_p          : nucleus sampling — garde le noyau de proba cumulée >= p
            eos_token_id   : stop dès que ce token est généré (optionnel)

        Returns:
            input_ids : [batch, prompt_len + nb_tokens_générés]
        """
        was_training = self.training
        self.eval()
        device = input_ids.device

        with torch.no_grad():

            # ── Tronquer si prompt dépasse max_seq_len ───────────
            if input_ids.size(1) > self.max_seq_len:
                input_ids = input_ids[:, -self.max_seq_len:]

            # ── PREFILL : forward sur le prompt complet ──────────
            # past_kv=None, use_kv_cache=True → initialise le cache
            # Les logits[:, -1, :] donnent directement la distribution
            # du PREMIER token à générer → on ne re-traite pas le
            # dernier token du prompt dans la boucle de decode.
            prefill_logits, _, past_kv = self.forward(
                input_ids,
                use_kv_cache=True,
            )
            # past_kv : List[KVCache], chaque entry = (k, v)
            #   shape : [batch, n_kv_heads, prompt_len, head_dim]

            # Logits du premier token à générer (depuis le prefill)
            next_logits = prefill_logits[:, -1, :]   # [batch, vocab_size]

            for step in range(max_new_tokens):

                logits = next_logits   # [batch, vocab_size]

                # ── Greedy ───────────────────────────────────────
                if temperature == 0.0:
                    next_token = logits.argmax(dim=-1, keepdim=True)
                else:
                    # ── Temperature ──────────────────────────────
                    logits = logits / temperature

                    # ── top_k ────────────────────────────────────
                    if top_k is not None:
                        k         = min(top_k, logits.size(-1))
                        topk_v, _ = torch.topk(logits, k)
                        logits    = logits.masked_fill(logits < topk_v[:, [-1]], float('-inf'))

                    # ── top_p (nucleus sampling) ──────────────────
                    # Appliqué après top_k si les deux sont fournis.
                    # Algorithme :
                    #   1. Trier les logits par ordre décroissant
                    #   2. Convertir en probs (softmax)
                    #   3. Calculer la somme cumulée
                    #   4. Masquer tout ce qui fait dépasser le seuil p
                    #   5. Remettre dans l'ordre original
                    if top_p is not None and top_p < 1.0:
                        sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=True)
                        sorted_probs              = F.softmax(sorted_logits, dim=-1)
                        cumulative_probs          = torch.cumsum(sorted_probs, dim=-1)

                        # Décaler d'un cran pour inclure le premier token qui dépasse p
                        # Ex: probs=[0.6, 0.3, 0.1], p=0.8
                        #   cumsum = [0.6, 0.9, 1.0]
                        #   shifted = [0.0, 0.6, 0.9]
                        #   mask    = [F,   F,   T]   → garde les 2 premiers ✅
                        remove_mask   = (cumulative_probs - sorted_probs) >= top_p
                        sorted_logits = sorted_logits.masked_fill(remove_mask, float('-inf'))

                        # Remettre dans l'ordre original des tokens
                        logits = torch.zeros_like(logits).scatter_(
                            dim=1, index=sorted_idx, src=sorted_logits
                        )

                    # ── Sampling ─────────────────────────────────
                    probs      = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)   # [batch, 1]

                input_ids = torch.cat([input_ids, next_token], dim=1)

                # ── Stop sur EOS ─────────────────────────────────
                if eos_token_id is not None and (next_token == eos_token_id).all():
                    break

                # ── DECODE : forward sur le token généré ─────────
                # Met à jour next_logits ET past_kv pour le step suivant.
                # C'est ici que le KV cache est utilisé : on ne passe que
                # 1 token, le cache contient tout le contexte précédent.
                decode_logits, _, past_kv = self.forward(
                    next_token,
                    past_kv      = past_kv,
                    use_kv_cache = True,
                )
                next_logits = decode_logits[:, -1, :]   # [batch, vocab_size]

        if was_training:
            self.train()

        return input_ids

    # ─────────────────────────────────────────────────────────────
    # Utilitaires
    # ─────────────────────────────────────────────────────────────
    def resize_token_embeddings(self, new_vocab_size: int):
        if new_vocab_size == self.vocab_size:
            return
        print(f"📝 Resizing embeddings: {self.vocab_size} → {new_vocab_size}")

        old_emb = self.token_embeddings
        self.token_embeddings = nn.Embedding(new_vocab_size, self.embed_dim)
        n = min(old_emb.num_embeddings, new_vocab_size)
        with torch.no_grad():
            self.token_embeddings.weight.data[:n] = old_emb.weight.data[:n]

        self.output_head        = nn.Linear(self.embed_dim, new_vocab_size, bias=False)
        self.output_head.weight = self.token_embeddings.weight
        self.vocab_size         = new_vocab_size
        print(f"   ✅ Embeddings resized to {new_vocab_size}")

    def count_parameters(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        return {
            'total_M': round(total / 1e6, 2),
        }

    def get_config(self) -> dict:
        return {
            'vocab_size':            self.vocab_size,
            'embed_dim':             self.embed_dim,
            'num_heads':             self.num_heads,
            'num_layers':            self.num_layers,
            'max_seq_len':           self.max_seq_len,
            'use_rope':              self.use_rope,
            'use_swiglu':            self.use_swiglu,
            'n_kv_heads':            self.n_kv_heads,
            'use_qk_norm':           self.use_qk_norm,
            'use_flash_attn':        self.use_flash_attn,
        }