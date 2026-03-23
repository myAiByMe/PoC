#!/usr/bin/env python3
"""
sft_gnt.py — GNT v1
=====================
SFT en 2 phases :
  Phase A — Think + Conversationnel (lr=2e-5)
  Phase B — Sandbox Python (lr=5e-6, loss pondérée)

DATASETS Phase A :
  smol-smoltalk           30%
  DailyDialog             10%
  Mixture-of-Thoughts     50%  ← <think> natif DeepSeek-R1
  NuminaMath              10%

DATASETS Phase B :
  Magicoder-Evol-Instruct 40%
  CodeFeedback            35%
  Python-Edu-Distilled    25%

LOSS MASKING :
  Phase A : loss sur tout le bloc assistant (think inclus)
  Phase B : loss pondérée — code×1.5, output×0.5

TOKENS SPÉCIAUX :
  <think> </think> <code> </code> <output> </output>

USAGE :
  python3.10 sft_gnt.py --phase A
  python3.10 sft_gnt.py --phase B
  python3.10 sft_gnt.py --phase A --no-compile
"""

import os
os.environ["TORCHINDUCTOR_CACHE_DIR"]      = "./CompileCache"
os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
os.makedirs("./CompileCache", exist_ok=True)

import sys
import time
import math
import json
import gc
import traceback
import argparse
import torch
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from typing import Optional, List, Tuple

torch.set_float32_matmul_precision('high')

# ── Paths ─────────────────────────────────────────────────────────────────────
_root = os.path.dirname(__file__)
for _p in ['Core/Model', 'Core/Attention', 'Core/FeedForward', 'Core/TransformerBlock']:
    sys.path.append(os.path.join(_root, _p))

from GNT import GNT

# ── Args ──────────────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--phase',        choices=['A', 'B'], default='A')
    p.add_argument('--no-compile',   action='store_true')
    p.add_argument('--compile-mode', default='default',
                   choices=['default', 'reduce-overhead', 'max-autotune'])
    p.add_argument('--max-samples',  type=int, default=None)
    p.add_argument('--batch-size',   type=int, default=2)
    p.add_argument('--grad-accum',   type=int, default=8)
    p.add_argument('--seq-len',      type=int, default=1024)
    return p.parse_args()

ARGS   = get_args()
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ── Config modèle GNT ─────────────────────────────────────────────────────────
MODEL_CFG = dict(
    embed_dim           = 768,
    num_heads           = 12,
    n_kv_heads          = 4,
    num_layers          = 18,
    rel_rank            = 32,
    max_seq_len         = ARGS.seq_len,
    dropout             = 0.0,
    attn_every_n_layers = 4,
    use_qk_norm         = True,
    conv_kernel         = 4,
)

# ── Config SFT par phase ──────────────────────────────────────────────────────
PHASE_CFG = {
    'A': {
        'name'          : 'Think + Conversationnel',
        'pretrain_ckpt' : './Model/gnt_pretrain.pt',
        'sft_ckpt'      : './Model/gnt_sft_phaseA.pt',
        'lr'            : 2e-5,
        'epochs'        : 1,
        'batch_size'    : 2,
        'grad_accum'    : 16,     # batch effectif = 32
        'max_grad_norm' : 1.0,
        'warmup_ratio'  : 0.03,
        'weight_decay'  : 0.01,
        'val_every'     : 100,
        'save_every'    : 500,
        'max_samples'   : 60_000,
        # Loss weights Phase A — uniforme sur tout le bloc assistant
        'loss_weights'  : {
            'think'    : 1.0,
            'code'     : 1.0,
            'output'   : 1.0,
            'response' : 1.0,
        },
        'datasets': [
            {
                'name'   : 'HuggingFaceTB/smol-smoltalk',
                'split'  : 'train',
                'weight' : 0.30,
                'type'   : 'messages',
                'keys'   : {'messages': 'messages'},
            },
            {
                'name'   : 'daily_dialog',
                'split'  : 'train',
                'weight' : 0.10,
                'type'   : 'dialog',
                'keys'   : {'dialog': 'dialog'},
            },
            {
                'name'   : 'open-r1/Mixture-of-Thoughts',
                'split'  : 'train',
                'weight' : 0.50,
                'type'   : 'messages',
                'keys'   : {'messages': 'messages'},
            },
            {
                'name'   : 'AI-MO/NuminaMath-CoT',
                'split'  : 'train',
                'weight' : 0.10,
                'type'   : 'qa',
                'keys'   : {'problem': 'problem', 'solution': 'solution'},
            },
        ],
    },
    'B': {
        'name'          : 'Sandbox Python',
        'pretrain_ckpt' : './Model/gnt_sft_phaseA.pt',  # part de Phase A
        'sft_ckpt'      : './Model/gnt_sft_phaseB.pt',
        'lr'            : 5e-6,   # plus faible — fine-tuning précis
        'epochs'        : 1,
        'batch_size'    : 2,
        'grad_accum'    : 16,
        'max_grad_norm' : 1.0,
        'warmup_ratio'  : 0.03,
        'weight_decay'  : 0.01,
        'val_every'     : 100,
        'save_every'    : 500,
        'max_samples'   : 40_000,
        # Loss weights Phase B — code plus important
        'loss_weights'  : {
            'think'    : 1.0,
            'code'     : 1.5,   # code = apprendre à générer Python correct
            'output'   : 0.5,   # output déterministe = moins de signal
            'response' : 1.0,
        },
        'datasets': [
            {
                'name'   : 'ise-uiuc/Magicoder-Evol-Instruct-110K',
                'split'  : 'train',
                'weight' : 0.40,
                'type'   : 'code_instruct',
                'keys'   : {'instruction': 'instruction', 'response': 'response'},
            },
            {
                'name'   : 'm-a-p/CodeFeedback-Filtered-Instruction',
                'split'  : 'train',
                'weight' : 0.35,
                'type'   : 'code_instruct',
                'keys'   : {'instruction': 'query', 'response': 'answer'},
            },
            {
                'name'   : 'TokenBender/python_edu_instruct',
                'split'  : 'train',
                'weight' : 0.25,
                'type'   : 'code_instruct',
                'keys'   : {'instruction': 'instruction', 'response': 'output'},
                'fallback': 'ise-uiuc/Magicoder-OSS-Instruct-75K',
            },
        ],
    },
}

SYSTEM_PROMPT_A = (
    "You are GNT, a helpful AI assistant. "
    "Use <think>...</think> to reason step by step before answering."
)
SYSTEM_PROMPT_B = (
    "You are GNT, a helpful AI assistant with Python sandbox capabilities. "
    "Use <think>...</think> to reason. "
    "Use <code>...</code> to write Python. "
    "Results appear in <output>...</output>."
)

# ── Tokenizer ─────────────────────────────────────────────────────────────────
print('\nTokenizer...')
_tok_dir = Path('./data/tokenizer_gnt')
if _tok_dir.exists():
    tokenizer = AutoTokenizer.from_pretrained(str(_tok_dir))
else:
    from transformers import AutoTokenizer as AT
    tokenizer = AT.from_pretrained('HuggingFaceTB/cosmo2-tokenizer')
    tokenizer.add_special_tokens({'additional_special_tokens': [
        '<think>', '</think>', '<code>', '</code>', '<output>', '</output>'
    ]})

tokenizer.pad_token    = tokenizer.eos_token
tokenizer.padding_side = 'right'

VOCAB_SIZE     = len(tokenizer)
EOS_ID         = tokenizer.eos_token_id
THINK_S        = tokenizer.convert_tokens_to_ids('<think>')
THINK_E        = tokenizer.convert_tokens_to_ids('</think>')
CODE_S         = tokenizer.convert_tokens_to_ids('<code>')
CODE_E         = tokenizer.convert_tokens_to_ids('</code>')
OUT_S          = tokenizer.convert_tokens_to_ids('<output>')
OUT_E          = tokenizer.convert_tokens_to_ids('</output>')
IM_START       = tokenizer.convert_tokens_to_ids('<|im_start|>')
IM_END         = tokenizer.convert_tokens_to_ids('<|im_end|>')

print(f'  vocab={VOCAB_SIZE}  eos={EOS_ID}')
print(f'  <think>={THINK_S}  </think>={THINK_E}')
print(f'  <code>={CODE_S}  </code>={CODE_E}')
print(f'  <output>={OUT_S}  </output>={OUT_E}')


# ── Formatage ChatML ──────────────────────────────────────────────────────────
def format_messages(messages: List[dict], system_prompt: str) -> str:
    """Formate une liste de messages en ChatML GNT."""
    text = f'<|im_start|>system\n{system_prompt}<|im_end|>\n'
    for msg in messages:
        role    = msg.get('role', 'user')
        content = msg.get('content', '') or ''
        text   += f'<|im_start|>{role}\n{content}<|im_end|>\n'
    return text


def format_qa(question: str, answer: str, system_prompt: str) -> str:
    """Formate une paire Q/A en ChatML."""
    return (
        f'<|im_start|>system\n{system_prompt}<|im_end|>\n'
        f'<|im_start|>user\n{question}<|im_end|>\n'
        f'<|im_start|>assistant\n{answer}<|im_end|>\n'
    )


def format_dialog(dialog: List[str], system_prompt: str) -> str:
    """Formate un dialogue DailyDialog en ChatML."""
    text  = f'<|im_start|>system\n{system_prompt}<|im_end|>\n'
    roles = ['user', 'assistant']
    for i, utt in enumerate(dialog):
        role  = roles[i % 2]
        text += f'<|im_start|>{role}\n{utt.strip()}<|im_end|>\n'
    return text


def convert_code_blocks(text: str) -> str:
    """Convertit ```python blocks vers <code> tokens GNT."""
    import re
    text = re.sub(
        r'```python\n(.*?)```',
        lambda m: f'<code>\n{m.group(1)}</code>',
        text, flags=re.DOTALL,
    )
    # Blocs génériques si ressemblent à du Python
    def maybe_conv(m):
        c = m.group(1)
        if any(s in c for s in ['print(', 'def ', 'import ', ' = ', 'for ', 'if ']):
            return f'<code>\n{c}</code>'
        return m.group(0)
    text = re.sub(r'```\n(.*?)```', maybe_conv, text, flags=re.DOTALL)
    # Output → <output>
    text = re.sub(
        r'(?:Output|Result):\n((?:(?!(?:Output|Result):|\n\n).)+)',
        lambda m: f'<output>\n{m.group(1).rstrip()}\n</output>\n',
        text, flags=re.DOTALL | re.IGNORECASE,
    )
    return text


# ── Loss masking par segment ───────────────────────────────────────────────────
def compute_segment_weights(
    ids          : List[int],
    loss_weights : dict,
    phase        : str,
) -> List[float]:
    """
    Calcule un poids par token selon son segment :
      - system / user         → 0.0  (jamais dans la loss)
      - assistant think       → loss_weights['think']
      - assistant code        → loss_weights['code']
      - assistant output      → loss_weights['output']
      - assistant response    → loss_weights['response']

    Retourne une liste de poids de même longueur que ids.
    """
    weights = [0.0] * len(ids)

    in_assistant = False
    segment      = 'response'  # segment courant dans le bloc assistant

    i = 0
    while i < len(ids):
        tok = ids[i]

        # Détection <|im_start|>
        if tok == IM_START:
            # Lire le rôle (token suivant)
            if i + 1 < len(ids):
                role_toks = []
                j = i + 1
                while j < len(ids) and ids[j] != tokenizer.encode('\n', add_special_tokens=False)[0]:
                    role_toks.append(ids[j])
                    j += 1
                role_text = tokenizer.decode(role_toks).strip()
                in_assistant = (role_text == 'assistant')
                segment      = 'response'
            i += 1
            continue

        if tok == IM_END:
            in_assistant = False
            i += 1
            continue

        if not in_assistant:
            i += 1
            continue

        # Dans le bloc assistant — détecter les segments
        if tok == THINK_S:
            segment = 'think'
        elif tok == THINK_E:
            segment = 'response'
        elif tok == CODE_S:
            segment = 'code'
        elif tok == CODE_E:
            segment = 'response'
        elif tok == OUT_S:
            segment = 'output'
        elif tok == OUT_E:
            segment = 'response'

        # Appliquer le poids
        weights[i] = loss_weights.get(segment, 1.0)
        i += 1

    return weights


# ── Dataset SFT ───────────────────────────────────────────────────────────────
class GNTSFTDataset(Dataset):
    def __init__(
        self,
        examples     : List[str],   # textes déjà formatés en ChatML
        max_seq_len  : int,
        loss_weights : dict,
        phase        : str,
    ):
        self.samples     = []
        self.max_seq_len = max_seq_len
        skipped          = 0

        print(f'  Tokenisation {len(examples):,} exemples...')
        for text in tqdm(examples, desc='  Tokenize', leave=False):
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) < 8:
                skipped += 1
                continue

            ids = ids[:max_seq_len + 1]

            input_ids = ids[:-1]
            targets   = ids[1:]
            weights   = compute_segment_weights(input_ids, loss_weights, phase)

            # Vérifier qu'il y a du signal dans la loss
            if sum(w > 0 for w in weights) < 2:
                skipped += 1
                continue

            self.samples.append((
                torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(targets,   dtype=torch.long),
                torch.tensor(weights,   dtype=torch.float),
            ))

        print(f'  Samples : {len(self.samples):,}  |  Skipped : {skipped}')

    def __len__(self):  return len(self.samples)
    def __getitem__(self, i): return self.samples[i]


def collate_fn(batch):
    ids_list, tgt_list, w_list = zip(*batch)
    max_len = max(x.size(0) for x in ids_list)
    B = len(batch)
    ids = torch.zeros(B, max_len, dtype=torch.long)
    tgt = torch.full((B, max_len), -100, dtype=torch.long)
    w   = torch.zeros(B, max_len, dtype=torch.float)
    for i, (x, y, ww) in enumerate(zip(ids_list, tgt_list, w_list)):
        L = x.size(0)
        ids[i, :L] = x
        tgt[i, :L] = y
        w[i, :L]   = ww
    return ids, tgt, w


# ── Chargement datasets ───────────────────────────────────────────────────────
def load_phase_data(cfg: dict, max_samples: Optional[int]) -> List[str]:
    from datasets import load_dataset

    phase      = ARGS.phase
    sys_prompt = SYSTEM_PROMPT_A if phase == 'A' else SYSTEM_PROMPT_B
    total_max  = max_samples or cfg['max_samples']
    all_texts  = []

    for ds_cfg in cfg['datasets']:
        n_target = int(total_max * ds_cfg['weight'])
        print(f'\n  → {ds_cfg["name"]}  ({ds_cfg["weight"]*100:.0f}%  ~{n_target:,} exemples)')

        try:
            ds = load_dataset(ds_cfg['name'], split=ds_cfg['split'])
        except Exception as e:
            fallback = ds_cfg.get('fallback')
            if fallback:
                print(f'    ⚠️  Fallback vers {fallback}')
                ds = load_dataset(fallback, split='train')
            else:
                print(f'    ❌ Erreur : {e} — skip')
                continue

        ds = ds.shuffle(seed=42).select(range(min(n_target * 2, len(ds))))

        texts = []
        for ex in ds:
            dtype = ds_cfg['type']
            try:
                if dtype == 'messages':
                    msgs = ex.get(ds_cfg['keys']['messages'], [])
                    if not msgs: continue
                    text = format_messages(msgs, sys_prompt)

                elif dtype == 'dialog':
                    dlg = ex.get(ds_cfg['keys']['dialog'], [])
                    if not dlg or len(dlg) < 2: continue
                    text = format_dialog(dlg, sys_prompt)

                elif dtype == 'qa':
                    q = ex.get(ds_cfg['keys']['problem'], '')
                    a = ex.get(ds_cfg['keys']['solution'], '')
                    if not q or not a: continue
                    text = format_qa(q, a, sys_prompt)

                elif dtype == 'code_instruct':
                    inst = ex.get(ds_cfg['keys']['instruction'], '')
                    resp = ex.get(ds_cfg['keys']['response'], '')
                    if not inst or not resp: continue
                    resp = convert_code_blocks(resp)
                    text = format_qa(inst, resp, sys_prompt)

                else:
                    continue

                texts.append(text)
                if len(texts) >= n_target:
                    break

            except Exception:
                continue

        print(f'    ✅ {len(texts):,} exemples formatés')
        all_texts.extend(texts)

    return all_texts


# ── Scheduler cosine + warmup ─────────────────────────────────────────────────
def get_lr(step: int, total: int, cfg: dict) -> float:
    warmup = max(1, int(total * cfg['warmup_ratio']))
    min_lr = cfg['lr'] * 0.1
    if step < warmup:
        return cfg['lr'] * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return min_lr + (cfg['lr'] - min_lr) * 0.5 * (1 + math.cos(math.pi * p))


# ── Muon + MARS ───────────────────────────────────────────────────────────────
def _zeropower(G, steps=5):
    assert G.ndim >= 2
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_shape = G.shape
    if G.ndim > 2:
        G = G.reshape(G.shape[0], -1)
    X = G.bfloat16() / (G.norm() + 1e-7)
    if G.size(0) > G.size(1): X = X.mT
    for _ in range(steps):
        A = X @ X.mT; B = b*A + c*(A@A); X = a*X + B@X
    if G.size(0) > G.size(1): X = X.mT
    return X.to(G.dtype).reshape(orig_shape)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True,
                 ns_steps=3, weight_decay=0.0, use_mars=True, mars_gamma=0.025):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                     ns_steps=ns_steps, weight_decay=weight_decay,
                                     use_mars=use_mars, mars_gamma=mars_gamma))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom, nest = group['lr'], group['momentum'], group['nesterov']
            ns, wd = group['ns_steps'], group['weight_decay']
            use_mars, mg = group.get('use_mars', True), group.get('mars_gamma', 0.025)
            for p in group['params']:
                if p.grad is None or p.grad.ndim < 2: continue
                g = p.grad
                s = self.state[p]
                if use_mars:
                    if 'prev_grad' not in s: s['prev_grad'] = torch.zeros_like(g)
                    prev = s['prev_grad']
                    c_t  = torch.clamp((mg/(1-mg))*(g.norm()+1e-8)/(prev.norm()+1e-8), max=1.0)
                    g    = g + c_t * (g - prev)
                    s['prev_grad'].copy_(p.grad)
                if 'buf' not in s: s['buf'] = torch.zeros_like(g)
                buf = s['buf']
                buf.mul_(mom).add_(g)
                g   = (g + mom*buf) if nest else buf
                g   = _zeropower(g, steps=ns)
                g   = g * max(g.size(0), g.size(1)) ** 0.5
                if wd: p.mul_(1. - lr*wd)
                p.add_(g, alpha=-lr)


def configure_optimizers(model, lr, weight_decay):
    EXCLUDE = {'token_embeddings.weight', 'output_head.weight'}
    muon_p, adamw_d, adamw_n = [], [], []
    for pn, p in model.named_parameters():
        if not p.requires_grad: continue
        if pn in EXCLUDE: adamw_n.append(p); continue
        if p.ndim >= 2 and 'norm' not in pn.lower() and 'embed' not in pn.lower():
            muon_p.append(p)
        elif p.ndim >= 2: adamw_d.append(p)
        else: adamw_n.append(p)

    muon  = Muon([{'params': muon_p, 'is_muon': True}],
                 lr=lr*5, momentum=0.95, weight_decay=weight_decay)
    adamw = torch.optim.AdamW(
        [{'params': adamw_d, 'weight_decay': weight_decay},
         {'params': adamw_n, 'weight_decay': 0.0}],
        lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=True,
    )
    print(f'  Muon+MARS : {sum(p.numel() for p in muon_p)/1e6:.2f}M  lr={lr*5:.2e}')
    print(f'  AdamW     : {(sum(p.numel() for p in adamw_d)+sum(p.numel() for p in adamw_n))/1e6:.2f}M  lr={lr:.2e}')
    return muon, adamw


# ── Validation ────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, val_loader, phase_cfg) -> float:
    model.eval()
    total, n = 0.0, 0
    ae  = DEVICE == 'cuda'
    adt = torch.bfloat16 if ae else torch.float32
    for ids, tgt, w in val_loader:
        ids, tgt, w = ids.to(DEVICE), tgt.to(DEVICE), w.to(DEVICE)
        with torch.amp.autocast(DEVICE, dtype=adt, enabled=ae):
            logits, _, _ = model(ids)
            loss_raw = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                tgt.reshape(-1),
                ignore_index=-100,
                reduction='none',
            )
            w_flat = w.reshape(-1)
            n_tok  = w_flat.sum().clamp(min=1)
            loss   = (loss_raw * w_flat).sum() / n_tok
        total += loss.item(); n += 1
        if n >= 50: break
    model.train()
    return total / max(n, 1)


# ── Save ──────────────────────────────────────────────────────────────────────
def save(model, optimizers, step, val_loss, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    m = model._orig_mod if hasattr(model, '_orig_mod') else model
    muon, adamw = optimizers
    torch.save({
        'model_state_dict'  : m.state_dict(),
        'muon_state_dict'   : muon.state_dict(),
        'adamw_state_dict'  : adamw.state_dict(),
        'step'              : step,
        'val_loss'          : val_loss,
    }, path + '.tmp')
    os.replace(path + '.tmp', path)
    print(f'\n  💾 SAVE step={step:,}  val_loss={val_loss:.4f}  [{path}]')


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    phase     = ARGS.phase
    cfg       = PHASE_CFG[phase]

    print()
    print('=' * 70)
    print(f'  GNT v1 — SFT Phase {phase} : {cfg["name"]}')
    print('=' * 70)
    print(f'  Ckpt in  : {cfg["pretrain_ckpt"]}')
    print(f'  Ckpt out : {cfg["sft_ckpt"]}')
    print(f'  LR       : {cfg["lr"]}  |  seq={MODEL_CFG["max_seq_len"]}')
    print(f'  Device   : {DEVICE}')
    if DEVICE == 'cuda':
        print(f'  GPU      : {torch.cuda.get_device_name(0)}')
        print(f'  VRAM     : {torch.cuda.get_device_properties(0).total_memory//1024**3} GB')
    print(f'  Loss weights : {cfg["loss_weights"]}')
    print('=' * 70)

    # ── Charger les données ───────────────────────────────────────────────────
    print('\nChargement datasets...')
    all_texts = load_phase_data(cfg, ARGS.max_samples)
    print(f'\n  Total : {len(all_texts):,} exemples')

    # Split train/val 98/2
    n_val    = max(100, int(len(all_texts) * 0.02))
    n_train  = len(all_texts) - n_val
    import random; random.seed(42); random.shuffle(all_texts)
    train_texts = all_texts[:n_train]
    val_texts   = all_texts[n_train:]

    train_ds = GNTSFTDataset(train_texts, MODEL_CFG['max_seq_len'],
                              cfg['loss_weights'], phase)
    val_ds   = GNTSFTDataset(val_texts,   MODEL_CFG['max_seq_len'],
                              cfg['loss_weights'], phase)

    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'],
                              shuffle=True, collate_fn=collate_fn,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg['batch_size']*2,
                              shuffle=False, collate_fn=collate_fn,
                              num_workers=2, pin_memory=True)

    # ── Modèle ────────────────────────────────────────────────────────────────
    print('\nChargement modèle...')
    model = GNT(vocab_size=VOCAB_SIZE, **MODEL_CFG).to(DEVICE)

    ckpt = torch.load(cfg['pretrain_ckpt'], map_location='cpu', weights_only=False)
    state = ckpt.get('model_state_dict', ckpt)
    state = {k.replace('_orig_mod.', ''): v for k, v in state.items()}
    missing, _ = model.load_state_dict(state, strict=False)
    print(f'  Weights OK  |  missing={len(missing)}')

    p = model.count_parameters()
    print(f'  Params : {p["total_M"]}M  |  Naylis : {p["naylis_K"]}K ({p["naylis_pct"]})')

    model = model.to(torch.bfloat16)

    # ── Compile ───────────────────────────────────────────────────────────────
    if not ARGS.no_compile and DEVICE == 'cuda':
        print('\ntorch.compile...')
        import torch._dynamo as _d
        _d.config.cache_size_limit = 256
        _d.config.suppress_errors  = True
        model = torch.compile(model)
        print('  OK')

    # ── Optimiseurs ───────────────────────────────────────────────────────────
    raw  = model._orig_mod if hasattr(model, '_orig_mod') else model
    opts = configure_optimizers(raw, cfg['lr'], cfg['weight_decay'])
    muon, adamw = opts

    total_steps = (len(train_loader) // cfg['grad_accum']) * cfg['epochs']
    print(f'\n  Total steps    : {total_steps:,}')
    print(f'  Batch effectif : {cfg["batch_size"] * cfg["grad_accum"]}')

    # ── Train loop ────────────────────────────────────────────────────────────
    print('\n' + '=' * 70)
    print(f'  SFT Phase {phase} START')
    print('=' * 70 + '\n')

    model.train()
    ae  = DEVICE == 'cuda'
    adt = torch.bfloat16 if ae else torch.float32

    global_step   = 0
    acc_steps     = 0
    acc_loss      = 0.0
    best_val_loss = float('inf')
    history       = []
    t0            = time.time()

    muon.zero_grad(set_to_none=True)
    adamw.zero_grad(set_to_none=True)

    pbar = tqdm(train_loader, desc=f'SFT-{phase}', dynamic_ncols=True, colour='green')

    for ids, tgt, w in pbar:
        ids, tgt, w = ids.to(DEVICE), tgt.to(DEVICE), w.to(DEVICE)

        with torch.amp.autocast(DEVICE, dtype=adt, enabled=ae):
            logits, _, _ = model(ids)
            loss_raw = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                tgt.reshape(-1),
                ignore_index=-100,
                reduction='none',
            )
            w_flat = w.reshape(-1)
            n_tok  = w_flat.sum().clamp(min=1)
            loss   = (loss_raw * w_flat).sum() / n_tok
            loss   = loss / cfg['grad_accum']

        loss.backward()
        acc_loss  += loss.item()
        acc_steps += 1

        if acc_steps >= cfg['grad_accum']:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'])
            muon.step()
            adamw.step()

            lr = get_lr(global_step, total_steps, cfg)
            for pg in muon.param_groups:  pg['lr'] = lr * 5
            for pg in adamw.param_groups: pg['lr'] = lr

            muon.zero_grad(set_to_none=True)
            adamw.zero_grad(set_to_none=True)

            global_step += 1
            tl  = acc_loss
            ppl = math.exp(min(tl, 20))
            acc_loss  = 0.0
            acc_steps = 0

            pbar.set_postfix(
                loss=f'{tl:.4f}', ppl=f'{ppl:.1f}',
                lr=f'{lr:.2e}', step=global_step,
            )

            # Validation
            if global_step % cfg['val_every'] == 0:
                vl  = evaluate(model, val_loader, cfg)
                vpp = math.exp(min(vl, 20))
                elapsed = (time.time() - t0) / 60
                pbar.write(
                    f'  [val step={global_step:,}] '
                    f'loss={vl:.4f}  ppl={vpp:.2f}  {elapsed:.1f}min'
                )

                # graph_scale monitoring
                m = model._orig_mod if hasattr(model, '_orig_mod') else model
                gs = [b.attention.graph_scale.abs().mean().item()
                      for b in m.blocks if hasattr(b, 'attention')
                      and hasattr(b.attention, 'graph_scale')]
                if gs:
                    pbar.write(
                        f'  [naylis step={global_step:,}] '
                        f'|graph_scale| avg={sum(gs)/len(gs):.5f}  max={max(gs):.5f}'
                    )

                history.append({
                    'step': global_step, 'phase': phase,
                    'val_loss': vl, 'val_ppl': vpp, 'lr': lr,
                })

                if vl < best_val_loss:
                    best_val_loss = vl
                    save(model, opts, global_step, vl, cfg['sft_ckpt'])

            elif global_step % cfg['save_every'] == 0:
                save(model, opts, global_step, -1.0, cfg['sft_ckpt'])

    # ── Fin ───────────────────────────────────────────────────────────────────
    elapsed = (time.time() - t0) / 60
    vl = evaluate(model, val_loader, cfg)
    print(f'\n{"="*70}\n  SFT Phase {phase} TERMINÉ\n{"="*70}')
    print(f'  Steps    : {global_step:,}  |  Temps : {elapsed:.1f}min')
    print(f'  Val loss : {vl:.4f}  |  Best  : {best_val_loss:.4f}')
    save(model, opts, global_step, vl, cfg['sft_ckpt'])

    hist_path = cfg['sft_ckpt'].replace('.pt', '_history.json')
    with open(hist_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f'  History  : {hist_path}')

    if phase == 'A':
        print('\n  → Lance maintenant : python3.10 sft_gnt.py --phase B')
    else:
        print('\n  → SFT complet. Lance les benchmarks : python3.10 benchmark.py')

    print('\nBye')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrompu')
    except Exception:
        print(traceback.format_exc())