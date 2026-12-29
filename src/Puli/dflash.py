"""Persistent DFlash-2 worker for Puli. The target owns sampling and verification."""

import ctypes as ct
import json
import os
import struct
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

BF = torch.bfloat16
WINDOW = 2048
WIDTH = 6656


def open_features(handle, rows, device):
    if not handle:
        return torch.empty(5, rows, WIDTH, device=device)
    # CUDA IPC exports a separate allocation. The pipe orders access: target
    # stream sync before request, worker stream sync before acknowledging.
    driver = ct.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")

    class Handle(ct.Structure):
        _fields_ = [("bytes", ct.c_ubyte * 64)]

    ptr = ct.c_uint64()
    status = driver.cuIpcOpenMemHandle_v2(ct.byref(ptr), Handle.from_buffer_copy(handle), 1)
    if status:
        raise RuntimeError(f"CUDA IPC open failed ({status})")

    class View:
        def __init__(self):
            self.__cuda_array_interface__ = {
                "shape": (5, rows, WIDTH),
                "typestr": "<f4",
                "data": (ptr.value, False),
                "version": 3,
            }

    return torch.as_tensor(View(), device=device)


def repack(bits, scales, signed=True):
    # PyTorch's tiled INT4 kernel expects the first value in the high nibble,
    # biased by eight. Puli's head uses unsigned codes centered at 7.5.
    codes = (bits << 4) | (bits >> 4)
    if signed:
        codes ^= 0x88
    zero = torch.zeros_like(scales) if signed else scales * 0.5
    params = torch.stack((scales.T, zero.T), -1).to(BF).contiguous()
    return torch._convert_weight_to_int4pack(codes, 8), params


def convolve(x, coeff):
    cur, prev = coeff.unbind(2)
    return x * cur + F.pad(x[:, :-1], (0, 0, 1, 0)) * prev


class Drafter:
    def __init__(self, target, draft, slots, device):
        cfg = json.loads((draft / "config.json").read_text())
        spec = cfg["dflash_config"]
        if (
            cfg["architectures"] != ["DFlash2DraftModel"]
            or cfg["hidden_size"] != WIDTH
            or cfg["num_hidden_layers"] != 5
            or spec["target_layer_ids"] != [1, 13, 25, 37, 49]
            or spec["block_size"] != 16
            or spec["mask_token_id"] != 201818
        ):
            raise ValueError("Expected the Muse-Glimmer 1.5 30B DFlash-2 assistant")
        quant = cfg.get("quantization_config")
        if quant and (
            quant.get("quant_method") != "puli_dflash_symmetric_g64_v1" or quant.get("group_size") != 64
        ):
            raise ValueError("Unsupported draft quantization")
        self.device = device
        self.eager = bool(os.getenv("PULI_DRAFT_EAGER"))
        self.cuda = device.type == "cuda"
        self.graphs = {}
        self.load_weights(target, draft, device)
        if self.cuda:
            # Release packing temporaries before allocating the per-slot KV rings.
            torch.cuda.empty_cache()
        phase = torch.outer(
            torch.arange(131072 + 32, device=device).float(),
            500000.0 ** (-torch.arange(64, device=device).float() / 64),
        )
        self.cos, self.sin = phase.cos(), phase.sin()
        self.index = torch.arange(WINDOW, device=device)
        self.shift = torch.arange(8, device=device) * 3
        # 16 scratch rows per slot keep padded graph writes out of the ring.
        self.cache = torch.zeros(5, slots * (WINDOW + 16), 2, 8, 128, device=device, dtype=BF)

    def load_weights(self, target, draft, device):
        self.w = load_file(draft / "model.safetensors", device=str(device))
        self.packed = {}
        for key in list(self.w):
            if not key.endswith(".q4"):
                continue
            bits = self.w.pop(key)
            scale = self.w.pop(key[:-3] + ".scale")
            if bits.dtype != torch.uint8 or scale.shape != (len(bits), bits.shape[1] // 32):
                raise ValueError(f"Invalid G64 tensor {key}")
            if self.cuda:
                self.packed[key[:-3]] = repack(bits, scale)
            else:
                q = torch.stack((bits & 15, bits >> 4), -1).reshape(len(bits), -1, 64)
                self.w[key[:-3]] = (((q ^ 8).float() - 8) * scale.float()[:, :, None]).flatten(1).to(BF)
        # One gate/up GEMM and one key/value GEMM per layer.
        for i in range(5):
            for prefix, a, b in [("mlp.", "gate_proj", "up_proj"), ("self_attn.", "k_proj", "v_proj")]:
                left, right = [f"layers.{i}.{prefix}{k}.weight" for k in (a, b)]
                if left in self.packed:
                    x, y = self.packed[left], self.packed.pop(right)
                    self.packed[left] = torch.cat((x[0], y[0])), torch.cat((x[1], y[1]), 1)
                else:
                    self.w[left] = torch.cat((self.w[left], self.w.pop(right)))
        self.emb = load_file(target / "embedding.st", device=str(device))
        head = load_file(target / "head.st", device=str(device))
        self.rot = torch.ones(1, 1, device=device)
        for _ in range(9):
            pair = torch.cat((self.rot, self.rot), 1)
            self.rot = torch.cat((pair, torch.cat((self.rot, -self.rot), 1)))
        self.rot /= 512**0.5
        self.diag = head["lm_head.weight.d"].float()
        q, s = head["lm_head.weight.q"], head["lm_head.weight.s"]
        if self.cuda:
            self.packed["head.weight"] = repack(q, s, False)
        else:
            self.w["head.weight"] = torch.empty(len(q), WIDTH, device=device, dtype=BF)
            for start in range(0, len(q), 2048):
                sl = slice(start, start + 2048)
                codes = torch.stack((q[sl] & 15, q[sl] >> 4), -1).view(len(q[sl]), -1, 64)
                self.w["head.weight"][sl] = ((codes.float() - 7.5) * s[sl, :, None]).flatten(1)

    def linear(self, x, name):
        key = name + ".weight"
        if key in self.packed:
            w, scales = self.packed[key]
            return torch._weight_int4pack_mm(x.reshape(-1, x.size(-1)), w, 64, scales).view(
                *x.shape[:-1], -1
            )
        return F.linear(x, self.w[key])

    def norm(self, x, name):
        return F.rms_norm(x.float(), (x.size(-1),), self.w[name + ".weight"].float(), 1e-5).to(BF)

    def embed(self, ids):
        key = "model.language_model.embed_tokens.weight"
        a, b, c = self.emb[key + ".q"][ids].reshape(len(ids), -1, 3).int().unbind(-1)
        packed = a | (b << 8) | (c << 16)
        codes = ((packed[:, :, None] >> self.shift) & 7).reshape(len(ids), -1, 64)
        x = (codes.float() - 3.5) * self.emb[key + ".s"][ids].float()[:, :, None]
        return ((x.view(-1, 512) @ self.rot).view(-1, WIDTH) * self.emb[key + ".d"].float()).to(BF)

    def rope(self, x, pos):
        a, b = x.float().chunk(2, -1)
        c, s = self.cos[pos].unsqueeze(-2), self.sin[pos].unsqueeze(-2)
        return torch.cat((a * c - b * s, b * c + a * s), -1).to(BF)

    def prepare(self, x, name):
        delta = self.linear(x, name + ".kernel_projection").view(*x.shape[:2], 2, 2, 416, 1)
        coeff = delta + self.w[name + ".base_kernel"].view(1, 1, 2, 2, 416, 16)
        pre, post = coeff.flatten(-2).unbind(2)
        return convolve(x, pre), post

    def select(self, x, anchor):
        h = self.norm(x[:, 1:], "norm")
        # W = Hadamard(Q) * diagonal. Rotate the few input rows instead of
        # expanding 202048 head rows, retaining the packed INT4 head.
        rotated = ((h.float() * self.diag).reshape(-1, 512) @ self.rot).view_as(h).to(BF)
        scores, ids = self.linear(rotated, "head").topk(16)
        p = "candidate_selector."
        pred = torch.cat((anchor[:, None, None].expand(-1, 1, 16), ids[:, :-1]), 1)
        prev = self.w[p + "predecessor_codebook"][pred] * self.linear(
            h, p + "hidden_projection"
        ).unsqueeze(2)
        succ = self.w[p + "successor_codebook"][ids]
        edges = (scores.float().unsqueeze(-2) + prev.float() @ succ.float().transpose(-1, -2)).argmax(-1)
        index = torch.zeros_like(anchor[:, None])
        result = []
        for row, options in zip(edges.unbind(1), ids.unbind(1)):
            index = row.gather(1, index)
            result.append(options.gather(1, index))
        return torch.cat(result, 1).int()

    def step(self, features, meta, n, count, bucket, direct=False):
        slot, start, row, used, anchor = meta.unbind(1)
        base = slot[:, None] * (WINDOW + 16)
        j = self.index[:n]
        pos = start[:, None] + j
        idx = base + torch.where(j < used[:, None], pos % WINDOW, WINDOW + j)
        source = row[:, None] + torch.minimum(j, used[:, None] - 1)
        f = features[:, source].permute(1, 2, 0, 3).reshape(len(meta), n, -1).to(BF)
        context = self.norm(self.linear(f, "fc"), "hidden_norm")
        if count:
            end = start + used
            qp = end[:, None] + self.index[: count + 1]
            ids = torch.cat((anchor, anchor.new_full((1,), 201818)))
            emb = self.embed(ids)
            x = torch.cat((emb[:-1, None], emb[-1:].expand(len(meta), count, -1)), 1)
            history = self.index[:bucket]
            read = (base + history).flatten()
            mask = F.pad(history < end[:, None], (0, count + 1), value=True)[:, None, None, :]
            pos = torch.cat((pos, qp), 1)
        for i in range(5):
            p = f"layers.{i}."
            att = p + "self_attn."
            inputs = context
            if count:
                z, post = self.prepare(self.norm(x, p + "input_layernorm"), p + "attention_conv")
                q = self.rope(
                    self.norm(
                        self.linear(z, att + "q_proj").view(len(meta), -1, 32, 128), att + "q_norm"
                    ),
                    qp,
                )
                inputs = torch.cat((context, z), 1)
            k, v = self.linear(inputs, att + "k_proj").view(len(meta), -1, 2, 8, 128).unbind(2)
            k = self.rope(self.norm(k, att + "k_norm"), pos)
            new = torch.stack((k[:, :n], v[:, :n]), 2)
            self.cache[i].index_copy_(0, idx.flatten(), new.flatten(0, 1))
            if not count:
                continue
            if direct:
                # A short bucket ends after the last valid position. Its
                # unused suffix can hold the queries until verified rows
                # overwrite them. The full ring has 16 extra scratch rows.
                kv = self.cache[i, : bucket + count + 1]
                kv[bucket:, 0].copy_(k[0, n:])
                kv[bucket:, 1].copy_(v[0, n:])
                k, v = kv.unsqueeze(0).unbind(2)
            else:
                old = self.cache[i].index_select(0, read).view(len(meta), bucket, 2, 8, 128)
                k = torch.cat((old[:, :, 0], k[:, n:]), 1)
                v = torch.cat((old[:, :, 1], v[:, n:]), 1)
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, enable_gqa=True
            )
            y = y.transpose(1, 2).reshape(len(meta), count + 1, -1)
            x = x + convolve(self.linear(y, att + "o_proj"), post)
            z, post = self.prepare(self.norm(x, p + "post_attention_layernorm"), p + "mlp_conv")
            gate, up = self.linear(z, p + "mlp.gate_proj").chunk(2, -1)
            x = x + convolve(self.linear(F.silu(gate) * up, p + "mlp.down_proj"), post)
        if count:
            return self.select(x, anchor)

    def run(self, features, requests, count):
        n = max(r[3] for r in requests)
        if n > 16 and any(r[3] != n for r in requests):
            # A prefill can share a target submission with short decodes.
            # Never pad a decode to hundreds of rows (only 16 scratch rows).
            groups = {}
            for i, request in enumerate(requests):
                groups.setdefault(max(16, request[3]), []).append((i, request))
            result = [None] * len(requests)
            for group in groups.values():
                ids = self.run(features, [r for _, r in group], count)
                if count:
                    for (index, _), row in zip(group, ids.unbind()):
                        result[index] = row
            return torch.stack(result) if count else None
        end = max(r[1] + r[3] for r in requests)
        bucket = min(WINDOW, max(256, 1 << (end - 1).bit_length()))
        # History-only updates have no attention reads. Reuse a graph for
        # small verified blocks, with padding confined to the scratch rows.
        padded = count + 1 if count else 1 << (n - 1).bit_length()
        if not self.cuda or padded > 16 or n > padded or self.eager:
            return self.step(features, torch.tensor(requests, device=self.device), n, count, bucket)
        # Shapes depend on concurrency and context bucket, never on how many
        # proposals matched. Graphs must keep both input and output addresses.
        direct = bool(count) and len(requests) == 1 and requests[0][0] == 0
        key = (len(requests), count, bucket if count else padded, direct)
        if key not in self.graphs:
            if len(self.graphs) >= 12:
                self.graphs.pop(next(iter(self.graphs)))
            cpu = torch.tensor(requests, pin_memory=True)
            meta = cpu.to(self.device)
            self.step(features, meta, padded, count, bucket, direct)
            graph = torch.cuda.CUDAGraph()
            # The worker has its own non-default stream. Avoid global allocator
            # eviction and Python garbage collection on every new shape.
            graph.capture_begin()
            output = self.step(features, meta, padded, count, bucket, direct)
            graph.capture_end()
            self.graphs[key] = graph, cpu, meta, output
        graph, cpu, meta, output = self.graphs[key]
        cpu.copy_(torch.as_tensor(requests))
        meta.copy_(cpu, non_blocking=True)
        graph.replay()
        return output


def serve(model, features, host):
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    if host:
        staging = torch.empty(features.numel(), dtype=torch.float32, pin_memory=model.cuda)
        raw = memoryview(staging.numpy()).cast("B")
    out.write(b"2")  # Protocol 2 allows trailing history-only records.
    out.flush()
    while header := inp.read(12):
        rows, n, count = struct.unpack("<3i", header)
        if rows == -1:
            # Copy a prefix between a live slot and the snapshot slot.
            (length,) = struct.unpack("<i", inp.read(4))
            src, dst = n * (WINDOW + 16), count * (WINDOW + 16)
            model.cache[:, dst : dst + length].copy_(model.cache[:, src : src + length])
            continue
        requests = list(struct.iter_unpack("<5i", inp.read(20 * n)))
        if host:
            size = 5 * rows * WIDTH
            if inp.readinto(raw[: size * 4]) != size * 4:
                raise EOFError("Incomplete feature batch")
            features[:, :rows].copy_(staging[:size].view(5, rows, WIDTH), non_blocking=True)
        # History-only records follow the active queries. Do not run
        # their convolution, attention, MLP or vocabulary projection.
        split = n
        while split and requests[split - 1][4] < 0:
            split -= 1
        if split < n:
            model.run(features, requests[split:], 0)
        ids = model.run(features, requests[:split], count) if split else None
        if ids is not None:
            out.write(ids.cpu().numpy().tobytes())
        else:
            if model.cuda:
                torch.cuda.current_stream().synchronize()
            out.write(b"R")
        out.flush()


def main():
    target, draft, slots, batch, index, ipc, width = sys.argv[1:]
    torch.set_num_threads(4)
    if index == "auto":
        index = "0" if torch.cuda.is_available() else "-1"
    device = torch.device("cuda", int(index)) if int(index) >= 0 else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.set_stream(torch.cuda.Stream(device))
    handle = sys.stdin.buffer.read(64) if int(ipc) else None
    features = open_features(handle, int(batch), device)
    model = Drafter(Path(target), Path(draft), int(slots), device)
    if model.cuda and int(width):
        # Warm the first decode graph before the ready handshake. No target
        # work is in flight, and the first prompt replaces slot zero.
        features[:, :1].zero_()
        model.run(features, [(0, 0, 0, 1, 200000)], int(width))
        torch.cuda.current_stream().synchronize()
    serve(model, features, not handle)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
