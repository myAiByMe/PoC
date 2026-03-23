#!/usr/bin/env python3
"""
pretrain_gnt.py — GNT v1
=========================
Pretrain du Graph Neural Transformer sur le curriculum 5B tokens.

CONFIG :
  embed_dim=768  num_heads=12  n_kv_heads=4
  num_layers=32  rel_rank=48   max_seq_len=4096
  ~220M params

SCHEDULER : WSD (Warmup 3% → Stable → Decay 15%) par epoch
OPTIMIZER  : Muon+MARS (blocs) + AdamW (embed/norms)
DATA       : mmap numpy chunks 1B tokens chacun

USAGE :
  python3.10 pretrain_gnt.py
  python3.10 pretrain_gnt.py --no-compile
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
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer
from typing import Optional, List, Tuple

torch.set_float32_matmul_precision('high')

# ── Paths ─────────────────────────────────────────────────────────────────────
_root = os.path.dirname(__file__)
sys.path.append(os.path.join(_root, 'Core', 'Model'))
sys.path.append(os.path.join(_root, 'Core', 'Attention'))
sys.path.append(os.path.join(_root, 'Core', 'FeedForward'))
sys.path.append(os.path.join(_root, 'Core', 'TransformerBlock'))

from GNT import GNT

# ── Args ──────────────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--no-compile',   action='store_true')
    p.add_argument('--compile-mode', default='default',
                   choices=['default', 'reduce-overhead', 'max-autotune'])
    # ── Nouveaux args ──────────────────────────────────────────────────────
    p.add_argument('--batch-size',   type=int, default=2)
    p.add_argument('--grad-accum',   type=int, default=8)
    p.add_argument('--seq-len',      type=int, default=1024)
    return p.parse_args()

ARGS   = get_args()
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ── Config ────────────────────────────────────────────────────────────────────
CONFIG = {
    # Modèle GNT
    'vocab_size'            : None,   # rempli après tokenizer (49158 avec tokens spéciaux)
    'embed_dim'             : 768,
    'num_heads'             : 12,
    'n_kv_heads'            : 4,
    'num_layers'            : 18,
    'rel_rank'              : 32,
    'max_seq_len'           : ARGS.seq_len,    
    'dropout'               : 0.0,
    'attn_every_n_layers'   : 4,      # 1 NaylisBlock tous les 4 GDNBlocks
    'use_qk_norm'           : True,
    'conv_kernel'           : 4,

    # Training
    'batch_size'            : ARGS.batch_size,
    'gradient_accumulation' : ARGS.grad_accum,
    'max_grad_norm'         : 1.0,
    'learning_rate'         : 1.5e-3,
    'weight_decay'          : 0.1,
    'adam_beta1'            : 0.9,
    'adam_beta2'            : 0.95,
    'adam_eps'              : 1e-8,
    'warmup_ratio'          : 0.03,
    'decay_ratio'           : 0.15,
    'min_lr_ratio'          : 0.1,

    # Data
    'data_dir'              : './data',
    'tokenizer_dir'         : './data/tokenizer_gnt',  # tokenizer avec <think>
    'val_split_tokens'      : 10_000_000,   # 10M tokens pour validation
    'val_every_steps'       : 500,
    'val_batches'           : 50,
    'save_every_steps'      : 2_000,
    'naylis_log_every'      : 1_000,

    # Checkpoint
    'ckpt_path'             : './Model/gnt_pretrain.pt',

    # Compile
    'use_compile'           : not ARGS.no_compile,
    'compile_mode'          : ARGS.compile_mode,
    'num_workers'           : 1,
}

# ── Print header ──────────────────────────────────────────────────────────────
print('  ⚡ SDPA PyTorch — GNT v1')
print('=' * 70)
print('  GNT v1 — Pretrain')
print('=' * 70)
if DEVICE == 'cuda':
    print(f'  GPU  : {torch.cuda.get_device_name(0)}')
    print(f'  VRAM : {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB')
    cap = torch.cuda.get_device_capability()
    print(f'  SM   : {cap[0]}{cap[1]}')
print(f'  embed={CONFIG["embed_dim"]}  layers={CONFIG["num_layers"]}  '
      f'heads={CONFIG["num_heads"]}  kv={CONFIG["n_kv_heads"]}  '
      f'rel_rank={CONFIG["rel_rank"]}  seq={CONFIG["max_seq_len"]}')
print(f'  attn_every={CONFIG["attn_every_n_layers"]} layers')


# ── Tokenizer ─────────────────────────────────────────────────────────────────
print('\nTokenizer...')
tok_dir = Path(CONFIG['tokenizer_dir'])
if tok_dir.exists():
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
    print(f'  Tokenizer GNT chargé : vocab={len(tokenizer)}')
else:
    print('  ⚠️  Tokenizer GNT non trouvé — utilisation cosmo2 de base')
    tokenizer = AutoTokenizer.from_pretrained('HuggingFaceTB/cosmo2-tokenizer')

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

CONFIG['vocab_size'] = len(tokenizer)
EOS_ID = tokenizer.eos_token_id
THINK_START_ID = tokenizer.convert_tokens_to_ids('<think>')
THINK_END_ID   = tokenizer.convert_tokens_to_ids('</think>')
print(f'  vocab={len(tokenizer)}  eos={EOS_ID}')
print(f'  <think>={THINK_START_ID}  </think>={THINK_END_ID}')
CODE_START_ID = tokenizer.convert_tokens_to_ids('<code>')
CODE_END_ID   = tokenizer.convert_tokens_to_ids('</code>')
OUT_START_ID  = tokenizer.convert_tokens_to_ids('<output>')
OUT_END_ID    = tokenizer.convert_tokens_to_ids('</output>')
print(f'  <code>={CODE_START_ID}  </code>={CODE_END_ID}')
print(f'  <output>={OUT_START_ID}  </output>={OUT_END_ID}')


# ── Dataset mmap ──────────────────────────────────────────────────────────────
import numpy as np

def scan_chunks(data_dir: str):
    chunks = []
    for d in sorted(Path(data_dir).iterdir()):
        if not d.is_dir():
            continue
        f = d / 'tokens.npy'
        if not f.exists():
            # Compatibilité Naylis V1
            f = d / 'cosmopedia.npy'
        if f.exists():
            arr  = np.load(str(f), mmap_mode='r')
            chunks.append({'path': str(f), 'tokens': len(arr)})
    return chunks


class ChunkDataset:
    def __init__(self, path: str, val_tokens: int, seq_len: int, batch_size: int,
                 seed: int = 42):
        self.arr       = np.load(path, mmap_mode='r')
        n              = len(self.arr)
        self.train_arr = self.arr[:n - val_tokens]
        self.val_arr   = self.arr[n - val_tokens:]
        self.seq_len   = seq_len
        self.batch_size= batch_size
        self.seed      = seed

        # Précalcule les indices de début de chaque séquence et les shuffle
        n_train   = len(self.train_arr)
        n_seqs    = n_train // (seq_len + 1)
        starts    = np.arange(n_seqs) * (seq_len + 1)
        rng       = np.random.default_rng(seed)
        rng.shuffle(starts)
        self.starts = starts
        self.pos    = 0
        print(f'  Shuffle seed={seed}  séquences={n_seqs:,}')

    @property
    def n_train_batches(self):
        return len(self.starts) // self.batch_size

    def next_batch(self, device) -> Tuple[torch.Tensor, torch.Tensor]:
        L   = self.seq_len
        B   = self.batch_size
        ids = []
        for _ in range(B):
            if self.pos >= len(self.starts):
                # Epoch terminée : re-shuffle avec seed dérivé
                np.random.default_rng(self.seed + 1).shuffle(self.starts)
                self.pos = 0
            s = self.starts[self.pos]
            ids.append(self.train_arr[s : s + L + 1].astype(np.int64))
            self.pos += 1
        ids = np.stack(ids)
        x   = torch.from_numpy(ids[:, :-1]).to(device)
        y   = torch.from_numpy(ids[:, 1:]).to(device)
        return x, y

    def val_batches_iter(self, device, max_batches: int):
        L   = self.seq_len
        B   = self.batch_size
        arr = self.val_arr
        pos = 0
        n   = 0
        while pos + L + 1 <= len(arr) and n < max_batches:
            batch = []
            for _ in range(B):
                if pos + L + 1 > len(arr): break
                batch.append(arr[pos:pos+L+1].astype(np.int64))
                pos += L
            if not batch: break
            ids = np.stack(batch)
            x   = torch.from_numpy(ids[:, :-1]).to(device)
            y   = torch.from_numpy(ids[:, 1:]).to(device)
            yield x, y
            n += 1


# ── WSD Scheduler ─────────────────────────────────────────────────────────────
class WSDScheduler:
    def __init__(self, optimizers, max_lr, total_steps,
                 warmup_ratio=0.03, decay_ratio=0.15, min_lr_ratio=0.1):
        self.opts         = optimizers if isinstance(optimizers, list) else [optimizers]
        self.max_lr       = max_lr
        self.min_lr       = max_lr * min_lr_ratio
        self.total        = total_steps
        self.warmup       = max(1, int(total_steps * warmup_ratio))
        self.decay        = max(1, int(total_steps * decay_ratio))
        self.stable       = max(0, total_steps - self.warmup - self.decay)
        self.step_n       = 0

    def get_lr(self):
        s = self.step_n
        if s < self.warmup:
            return self.max_lr * (s / self.warmup)
        elif s < self.warmup + self.stable:
            return self.max_lr
        else:
            d = s - self.warmup - self.stable
            p = min(d / max(self.decay, 1), 1.0)
            return self.min_lr + (self.max_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * p))

    def step(self):
        lr = self.get_lr()
        self.step_n += 1
        for opt in self.opts:
            for pg in opt.param_groups:
                pg['lr'] = lr * 5.0 if pg.get('is_muon') else lr
        return lr

    def state_dict(self):  return {'step_n': self.step_n}
    def load_state_dict(self, d): self.step_n = d.get('step_n', 0)


# ── Muon + MARS ───────────────────────────────────────────────────────────────
def _zeropower_via_newtonschulz5(G, steps=5):
    assert G.ndim >= 2
    a, b, c = 3.4445, -4.7750, 2.0315
    # Flatten les tenseurs >2D en 2D pour Newton-Schulz
    # (gradient checkpointing peut produire des grads 4D)
    orig_shape = G.shape
    if G.ndim > 2:
        G = G.reshape(G.shape[0], -1)
    X = G.bfloat16() / (G.norm() + 1e-7)
    if G.size(0) > G.size(1): X = X.mT
    for _ in range(steps):
        A = X @ X.mT; B = b*A + c*(A@A); X = a*X + B@X
    if G.size(0) > G.size(1): X = X.mT
    X = X.to(G.dtype)
    return X.reshape(orig_shape)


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
            ns, wd        = group['ns_steps'], group['weight_decay']
            use_mars, mg  = group.get('use_mars', True), group.get('mars_gamma', 0.025)
            for p in group['params']:
                if p.grad is None or p.grad.ndim < 2: continue
                g = p.grad
                s = self.state[p]
                if use_mars:
                    if 'prev_grad' not in s:
                        s['prev_grad'] = torch.zeros_like(g)
                    prev = s['prev_grad']
                    c_t  = torch.clamp(
                        (mg / (1-mg)) * (g.norm()+1e-8) / (prev.norm()+1e-8), max=1.0)
                    g    = g + c_t * (g - prev)
                    s['prev_grad'].copy_(p.grad)
                if 'buf' not in s: s['buf'] = torch.zeros_like(g)
                buf = s['buf']
                buf.mul_(mom).add_(g)
                g   = (g + mom*buf) if nest else buf
                g   = _zeropower_via_newtonschulz5(g, steps=ns)
                g   = g * max(g.size(0), g.size(1)) ** 0.5
                if wd: p.mul_(1. - lr*wd)
                p.add_(g, alpha=-lr)


def configure_optimizers(model, cfg):
    EXCLUDE = {'token_embeddings.weight', 'output_head.weight'}
    muon_p, adamw_d, adamw_n = [], [], []
    for pn, p in model.named_parameters():
        if not p.requires_grad: continue
        if pn in EXCLUDE:
            adamw_n.append(p); continue
        if p.ndim >= 2 and 'norm' not in pn.lower() and 'embed' not in pn.lower():
            muon_p.append(p)
        elif p.ndim >= 2:
            adamw_d.append(p)
        else:
            adamw_n.append(p)

    muon  = Muon([{'params': muon_p, 'is_muon': True}],
                 lr=cfg['learning_rate']*5, momentum=0.95,
                 weight_decay=cfg['weight_decay'])
    _fused = torch.cuda.is_available()
    adamw = torch.optim.AdamW(
        [{'params': adamw_d, 'weight_decay': cfg['weight_decay']},
         {'params': adamw_n, 'weight_decay': 0.0}],
        lr=cfg['learning_rate'],
        betas=(cfg['adam_beta1'], cfg['adam_beta2']),
        eps=cfg['adam_eps'],
        fused=_fused,
    )
    print(f'  Muon+MARS  : {sum(p.numel() for p in muon_p)/1e6:.2f}M  lr={cfg["learning_rate"]*5:.2e}')
    print(f'  AdamW      : {(sum(p.numel() for p in adamw_d)+sum(p.numel() for p in adamw_n))/1e6:.2f}M  lr={cfg["learning_rate"]:.2e}  fused={_fused}')
    return muon, adamw


# ── Checkpoint ────────────────────────────────────────────────────────────────
def save_ckpt(model, optimizers, scheduler, meta, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    m     = model._orig_mod if hasattr(model, '_orig_mod') else model
    muon, adamw = optimizers
    torch.save({
        'model_state_dict'    : m.state_dict(),
        'muon_state_dict'     : muon.state_dict(),
        'adamw_state_dict'    : adamw.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'meta'                : meta,
        'config'              : CONFIG,
    }, path + '.tmp')
    os.replace(path + '.tmp', path)
    print(f'  💾 SAVE  step={meta["global_step"]:,}  [{path}]')


def load_ckpt(path):
    if not os.path.exists(path): return None
    return torch.load(path, map_location='cpu', weights_only=False)


# ── Validation ────────────────────────────────────────────────────────────────
@torch.no_grad()
def validate(model, ds, max_batches):
    model.eval()
    total, n = 0.0, 0
    ae  = DEVICE == 'cuda'
    adt = torch.bfloat16 if ae else torch.float32
    for x, y in ds.val_batches_iter(DEVICE, max_batches):
        with torch.amp.autocast(DEVICE, dtype=adt, enabled=ae):
            _, loss, _ = model(x, targets=y)
        total += loss.item(); n += 1
    model.train()
    return total / max(n, 1)


# ── Log graph_scale ───────────────────────────────────────────────────────────
def log_graph_scale(model, step):
    raw = model._orig_mod if hasattr(model, '_orig_mod') else model
    vals = []
    for b in raw.blocks:
        attn = getattr(b, 'attention', None)
        if attn is not None and hasattr(attn, 'graph_scale'):
            vals.append(attn.graph_scale.detach().abs().mean().item())
    if vals:
        avg = sum(vals) / len(vals)
        mx  = max(vals)
        print(f'  [gnt step={step:,}] |graph_scale| avg={avg:.5f}  max={mx:.5f}')


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print('\n' + '=' * 70)
    print('  SCAN CHUNKS')
    print('=' * 70)

    chunks = scan_chunks(CONFIG['data_dir'])
    if not chunks:
        print('  ❌ Aucun chunk trouvé dans', CONFIG['data_dir'])
        print('  → Lance : python3.10 dataset_gnt.py --phase 1')
        return

    print(f'  {len(chunks)} chunks disponibles :')
    for i, c in enumerate(chunks):
        print(f'    chunk_{i:03d} : {c["tokens"]/1e9:.3f}B tokens')

    total_train_tokens = sum(
        c['tokens'] - CONFIG['val_split_tokens'] for c in chunks
    )
    steps_per_token = 1 / (CONFIG['batch_size'] * CONFIG['max_seq_len'])
    total_steps     = int(total_train_tokens * steps_per_token / CONFIG['gradient_accumulation'])
    print(f'  Total steps estimés : {total_steps:,}')

    print('\n' + '=' * 70)
    print('  CRÉATION MODÈLE GNT')
    print('=' * 70)

    dtype = torch.bfloat16 if DEVICE == 'cuda' else torch.float32
    model = GNT(
        vocab_size          = CONFIG['vocab_size'],
        embed_dim           = CONFIG['embed_dim'],
        num_heads           = CONFIG['num_heads'],
        n_kv_heads          = CONFIG['n_kv_heads'],
        num_layers          = CONFIG['num_layers'],
        rel_rank            = CONFIG['rel_rank'],
        max_seq_len         = CONFIG['max_seq_len'],
        dropout             = CONFIG['dropout'],
        attn_every_n_layers = CONFIG['attn_every_n_layers'],
        use_qk_norm         = CONFIG['use_qk_norm'],
        conv_kernel         = CONFIG['conv_kernel'],
    ).to(dtype).to(DEVICE)

    p = model.count_parameters()
    print(f'  Params total : {p["total_M"]}M')
    print(f'  GDN          : {p["gdn_M"]}M')
    print(f'  Naylis       : {p["naylis_K"]}K = {p["naylis_pct"]}')
    print(f'  dtype        : {dtype}')

    if DEVICE == 'cuda':
        non_bf16 = [(n, prm.dtype) for n, prm in model.named_parameters()
                    if prm.dtype not in (torch.bfloat16, torch.int8, torch.int32, torch.long)]
        if non_bf16:
            print(f'  ⚠️  {len(non_bf16)} param(s) NON bf16 après init :')
            for n, dt in non_bf16[:10]:
                print(f'       {n}: {dt}')
            print('  ⚠️  Certains params ne sont pas bf16 — vérifier GNT.__init__')
        else:
            print('  ✅ Tous les poids sont en bf16')

    # Compile
    if CONFIG['use_compile'] and DEVICE == 'cuda':
        print('\ntorch.compile...')
        import torch._dynamo as _dynamo
        _dynamo.config.cache_size_limit = 256
        _dynamo.config.suppress_errors  = True
        model = torch.compile(model, mode=CONFIG['compile_mode'])
        print('  OK')

    # Optimiseurs
    raw   = model._orig_mod if hasattr(model, '_orig_mod') else model
    opts  = configure_optimizers(raw, CONFIG)
    muon, adamw = opts

    # Scheduler
    scheduler = WSDScheduler(
        list(opts), CONFIG['learning_rate'], total_steps,
        CONFIG['warmup_ratio'], CONFIG['decay_ratio'], CONFIG['min_lr_ratio'],
    )

    # Reprise checkpoint
    global_step = 0
    cp = load_ckpt(CONFIG['ckpt_path'])
    if cp is not None:
        raw.load_state_dict(cp['model_state_dict'], strict=False)
        muon.load_state_dict(cp.get('muon_state_dict', {}))
        adamw.load_state_dict(cp.get('adamw_state_dict', {}))
        scheduler.load_state_dict(cp.get('scheduler_state_dict', {}))
        global_step = cp.get('meta', {}).get('global_step', 0)
        print(f'\n  Reprise depuis step {global_step:,}')

    print('\n' + '=' * 70)
    print(f'  TRAINING START — {total_steps:,} steps')
    print('=' * 70)

    ae  = DEVICE == 'cuda'
    adt = torch.bfloat16 if ae else torch.float32

    model.train()
    history = []
    t0      = time.time()

    for chunk_idx, chunk_info in enumerate(chunks):
        print(f'\n{"="*70}')
        print(f'  Chunk : {chunk_info["path"]}')
        print('=' * 70)

        ds = ChunkDataset(
            chunk_info['path'],
            CONFIG['val_split_tokens'],
            CONFIG['max_seq_len'],
            CONFIG['batch_size'],
            seed=42 + chunk_idx,
        )
        print(f'  batches={ds.n_train_batches:,}  packing=ON')

        acc_steps  = 0
        acc_loss   = 0.0
        muon.zero_grad(set_to_none=True)
        adamw.zero_grad(set_to_none=True)

        pbar = tqdm(
            total = ds.n_train_batches,
            desc  = f'  GNT',
            dynamic_ncols=True,
            colour='cyan',
        )

        for _ in range(ds.n_train_batches):
            x, y = ds.next_batch(DEVICE)

            with torch.amp.autocast(DEVICE, dtype=adt, enabled=ae):
                _, loss, _ = model(x, targets=y)
                loss       = loss / CONFIG['gradient_accumulation']

            loss.backward()
            acc_loss  += loss.item()
            acc_steps += 1

            if acc_steps >= CONFIG['gradient_accumulation']:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), CONFIG['max_grad_norm']
                )
                muon.step()
                adamw.step()
                lr = scheduler.step()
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
                if global_step % CONFIG['val_every_steps'] == 0:
                    vl  = validate(model, ds, CONFIG['val_batches'])
                    vpp = math.exp(min(vl, 20))
                    elapsed = (time.time() - t0) / 60
                    pbar.write(
                        f'  [val  step={global_step:,}] '
                        f'loss={vl:.4f}  ppl={vpp:.2f}  {elapsed:.1f}min'
                    )
                    history.append({
                        'step': global_step, 'val_loss': vl, 'val_ppl': vpp
                    })

                # Graph scale
                if global_step % CONFIG['naylis_log_every'] == 0:
                    log_graph_scale(model, global_step)

                # Save
                if global_step % CONFIG['save_every_steps'] == 0:
                    save_ckpt(model, opts, scheduler,
                              {'global_step': global_step}, CONFIG['ckpt_path'])

            pbar.update(1)

        pbar.close()
        del ds; gc.collect()

    # Save final
    elapsed = (time.time() - t0) / 60
    print(f'\n{"="*70}\n  TRAINING TERMINÉ\n{"="*70}')
    print(f'  Steps : {global_step:,}  |  Temps : {elapsed:.1f}min')
    save_ckpt(model, opts, scheduler,
              {'global_step': global_step}, CONFIG['ckpt_path'])

    with open('./Model/gnt_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    print('  History : ./Model/gnt_history.json\n\nBye')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrompu')
    except Exception:
        print(traceback.format_exc())