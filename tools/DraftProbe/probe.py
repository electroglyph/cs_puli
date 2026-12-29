"""Greedy DFlash-2 compatibility test with cs_puli's resident packed target."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LLM = Path.home() / 'LLM'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--target', type=Path, default=LLM / 'Loyal-Puli-1.5-30B')
parser.add_argument('--draft', type=Path)
parser.add_argument('--limit', type=int, default=64, choices=range(2, 1025), metavar='2..1024')
parser.add_argument('--lengths', type=int, nargs='+', default=[4, 6, 8, 15])
parser.add_argument('--prompts', nargs='+', default=[
    'Why does ice float? Answer in one sentence.',
    'Write a Python function to check if a string is a palindrome.',
    'Return only JSON with keys name, age, city for Alice, 32, Paris.',
    'Describe a lighthouse in a storm in 90 words.',
    'Translate into Spanish: The meeting was postponed until next Friday.',
    'Write a SQL query that lists the three customers with the largest order totals.',
    'Explain why the seasons change to a curious child.',
    'A bike costs $80 after a 20 percent discount. What was its original price?'])
parser.add_argument('--reference', action='store_true', help='use the original BF16 CUDA reference loop')
parser.add_argument('--device',type=int,default=0)
parser.add_argument('--backend', choices=['cuda','vulkan'], default='cuda')
args = parser.parse_args()
if args.draft is None:
    args.draft = LLM / ('Muse-Glimmer-1.5-30B-assistant' if args.reference else
                        'Loyal-Puli-1.5-30B-DFlash2-QAT-INT4-G64-v2')
if not all(1 <= k <= 15 for k in args.lengths):
    parser.error('proposal lengths must be between 1 and 15')
exe = ROOT/'bin/Release/net11.0/DraftProbe'
if not args.reference:
    os.environ.setdefault('PULI_PYTHON', sys.executable)
    result = subprocess.run([exe, args.target, args.backend, str(args.device), args.draft, str(args.limit), *map(str,args.lengths)],
                            input=json.dumps(args.prompts)+'\n', text=True)
    sys.exit(result.returncode)
if args.backend != 'cuda' or args.device != 0:
    parser.error('the reference implementation requires CUDA')
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
sys.path.insert(0, str(args.target))
from codec import unpack

torch.set_grad_enabled(False)
torch.set_num_threads(4)
D = 'cuda'
cfg = json.loads((args.draft / 'config.json').read_text())
assert cfg['architectures'] == ['DFlash2DraftModel']
assert cfg['dflash_config']['target_layer_ids'] == [1, 13, 25, 37, 49]
w = load_file(args.draft / 'model.safetensors', device=D)
emb = load_file(args.target / 'embedding.st', device=D)
head_data = load_file(args.target / 'head.st', device=D)
head = torch.empty((202048, 6656), device=D, dtype=torch.bfloat16)
for start in range(0, len(head), 2048):
    sl = slice(start, start + 2048)
    head[sl] = unpack({k: v[sl] if v.ndim > 1 else v for k, v in head_data.items()
                       if k.startswith('lm_head.weight.')}, 'lm_head.weight')
del head_data
torch.cuda.empty_cache()
phase = torch.outer(torch.arange(2048, device=D).float(),
                    500000. ** (-torch.arange(64, device=D).float() / 64))
cos, sin = phase.cos()[:, None], phase.sin()[:, None]


def norm(x, name):
    return F.rms_norm(x.float(), (x.size(-1),), w[name + '.weight'].float(), 1e-5).bfloat16()


def linear(x, name):
    return F.linear(x, w[name + '.weight'])


def rope(x, offset):
    a, b = x.float().chunk(2, -1)
    r = slice(offset, offset + len(x))
    return torch.cat([a*cos[r] - b*sin[r], b*cos[r] + a*sin[r]], -1).bfloat16()


def convolve(x, coeff):
    cur, prev = coeff.unbind(1)
    return x * cur + F.pad(x[:-1], (0, 0, 1, 0)) * prev


def prepare(x, name):
    delta = linear(x, name + '.kernel_projection').view(len(x), 2, 2, 416, 1)
    coeff = delta + w[name + '.base_kernel'].view(1, 2, 2, 416, 16)
    pre, post = coeff.flatten(-2).unbind(1)
    return convolve(x, pre), post


def propose(context, anchor, count):
    # Full noncausal query block. Recompute context KV for these short probes.
    ids = torch.tensor([anchor] + [201818]*count, device=D)
    x = unpack({k: v[ids] if v.ndim > 1 else v for k, v in emb.items()},
               'model.language_model.embed_tokens.weight')
    for i in range(5):
        p = f'layers.{i}.'
        att = p + 'self_attn.'
        z, post = prepare(norm(x, p+'input_layernorm'), p+'attention_conv')
        kv = torch.cat([context, z])
        q = rope(norm(linear(z, att+'q_proj').view(-1, 32, 128), att+'q_norm'), len(context))
        k = rope(norm(linear(kv, att+'k_proj').view(-1, 8, 128), att+'k_norm'), 0)
        v = linear(kv, att+'v_proj').view(-1, 8, 128)
        y = F.scaled_dot_product_attention(*[t.transpose(0, 1).unsqueeze(0)
                                              for t in (q, k, v)], enable_gqa=True)
        x = x + convolve(linear(y[0].transpose(0, 1).reshape(len(x), -1), att+'o_proj'), post)
        z, post = prepare(norm(x, p+'post_attention_layernorm'), p+'mlp_conv')
        y = F.silu(linear(z, p+'mlp.gate_proj')) * linear(z, p+'mlp.up_proj')
        x = x + convolve(linear(y, p+'mlp.down_proj'), post)
    h = norm(x[1:], 'norm')
    scores, candidates = F.linear(h, head).topk(16)
    p = 'candidate_selector.'
    pred = torch.cat([candidates.new_full((1, 16), anchor), candidates[:-1]])
    prev = w[p+'predecessor_codebook'][pred] * linear(h, p+'hidden_projection')[:, None]
    succ = w[p+'successor_codebook'][candidates]
    edges = scores.float()[:, None] + torch.bmm(prev.float(), succ.float().transpose(1, 2))
    # Greedy conditional walk over the previous position's chosen candidate.
    edges = edges.argmax(-1).tolist()
    choices = candidates.tolist()
    index = 0
    out = []
    for row, options in zip(edges, choices):
        index = row[index]
        out.append(options[index])
    return out


def target(pos, ids, prompt, capture):
    proc.stdin.write((json.dumps(dict(Pos=pos, Ids=ids, Prompt=prompt, Capture=capture))+'\n').encode())
    proc.stdin.flush()
    rows = int.from_bytes(proc.stdout.read(4), 'little')
    if not 1 <= rows <= 512:
        raise RuntimeError(f'Probe failed at position {pos}, rows={rows}')
    result = np.frombuffer(proc.stdout.read(4*len(ids) if prompt is None else 4), np.float32)
    features = None
    if capture:
        raw = bytearray(proc.stdout.read(rows*6656*5*4))
        features = torch.frombuffer(raw, dtype=torch.float32).view(5, rows, 6656)
    return rows, result.astype(int).tolist(), features


def project(f):
    z = f.transpose(0, 1).reshape(f.shape[1], -1).to(D, torch.bfloat16)
    return norm(linear(z, 'fc'), 'hidden_norm')


def run(prompt, length, limit):
    pos, tokens, f = target(0, [], prompt, bool(length))
    if length:
        context = project(f)
    torch.cuda.synchronize()
    t = time.perf_counter()
    accepted = proposed = rounds = 0
    while len(tokens) < limit and tokens[-1] not in (200001, 200008):
        draft = propose(context, tokens[-1], length) if length else []
        _, verified, f = target(pos, [tokens[-1]]+draft, None, bool(length))
        rounds += 1
        proposed += length
        used = 0
        for j, token in enumerate(verified):
            tokens.append(token)
            used += 1
            match = j < length and token == draft[j]
            accepted += int(match)
            if not match or token in (200001, 200008) or len(tokens) == limit:
                break
        # Overwrite rejected KV rows at the next call. Retain only committed features.
        pos += used
        if length:
            context = torch.cat([context, project(f[:, :used])])
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t
    return tokens, dict(length=length, tokens=len(tokens), rounds=rounds, proposed=proposed,
                        accepted=accepted, decode_s=round(elapsed, 4),
                        tok_s=round((len(tokens)-1)/elapsed, 2))


with subprocess.Popen([str(exe), str(args.target)], stdin=subprocess.PIPE,
                      stdout=subprocess.PIPE) as proc:
    for k in [0]+args.lengths:
        run('Warmup', k, 5)
    for prompt in args.prompts:
        baseline, stats = run(prompt, 0, args.limit)
        print(json.dumps(dict(prompt=prompt, **stats, ids=baseline)), flush=True)
        for k in args.lengths:
            ids, stats = run(prompt, k, args.limit)
            print(json.dumps(dict(prompt=prompt, **stats, exact=ids == baseline, ids=ids)), flush=True)
