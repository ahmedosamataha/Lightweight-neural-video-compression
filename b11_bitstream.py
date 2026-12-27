#!/usr/bin/env python3
"""
B11 - rounding of the network weights and the version 2 video file (used from M3 on).

Three ways to choose the rounding grid of a trained network:
  tensor       one minimum and step per weight tensor, 2**bits levels (the M2 method)
  channel      one minimum and step per output channel of every convolution
  sensitivity  one step per tensor, chosen from how strongly rounding that tensor changes
               the picture: sensitive tensors get fine steps, the others coarse ones

File layout (version 2):
  "B11V" | version=2 | scheme | width | mlp_hidden | frames | wide flags | grid table | LZMA(weights)
Every weight is stored as a whole byte before LZMA (two bytes in the few tensors marked
"wide", which need more than 256 levels: small layers near the output, where a tiny error
shifts the whole picture). In M2 the 6-bit values were packed
tightly first, which hides the statistics LZMA needs and made those files larger.
"""
import lzma
import math
import struct

import numpy as np
import torch

from overfit_test import TinyNeRV

MAGIC = b"B11V"
VERSION = 2
SCHEMES = {"tensor": 0, "channel": 1, "sensitivity": 0}      # file only needs: grouped or not
HEAD = "<BBHHH"
WIDE = 4095
FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "lc": 0, "lp": 0, "pb": 0}]


def is_grouped(scheme_id, p):
    return scheme_id == 1 and p.dim() == 4


def grid_view(scheme_id, p):
    """Tensor as (groups, values): one group per output channel, or a single group."""
    return p.reshape(p.shape[0], -1) if is_grouped(scheme_id, p) else p.reshape(1, -1)


# ---------------------------------------------------------------- choosing the grid ---
def grid_uniform(model, bits, scheme="tensor"):
    """{name: (lo, step, levels)} with 2**bits levels between each group's min and max."""
    sid, levels, grid = SCHEMES[scheme], 2 ** bits - 1, {}
    for name, p in model.named_parameters():
        g = grid_view(sid, p.detach().float().cpu())
        lo, hi = g.min(1).values, g.max(1).values
        step = (hi - lo) / levels
        step[step <= 0] = 1.0
        if is_grouped(sid, p):                       # stored as 16-bit floats: widen a little
            lo = torch.from_numpy(np.nextafter(lo.numpy().astype(np.float16), np.float16(-np.inf)).astype(np.float32))
            step = (hi - lo) / levels
            step[step <= 0] = 1.0
            step = torch.from_numpy(np.nextafter(step.numpy().astype(np.float16), np.float16(np.inf)).astype(np.float32))
        grid[name] = (lo, step, levels)
    return sid, grid


def _zero_grid(p, step):
    """Grid of the given step that contains zero, with spare room on both sides (used by
    fine-tuning): 256 levels, or 4,096 if the step is too fine for that."""
    lo, hi = p.min().item(), p.max().item()
    step = float(np.float32(max(step, (hi - lo) / 4000, 1e-9)))
    k0, k1 = math.floor(lo / step), math.ceil(hi / step)
    levels = 255 if k1 - k0 <= 240 else WIDE
    k0 -= (levels - (k1 - k0)) // 2
    return torch.tensor([k0 * step]), torch.tensor([step]), levels


@torch.no_grad()
def measure_sensitivity(model, times):
    """Rounds one tensor at a time, from fine to coarse, and measures how much the picture
    changes (MSE against the unrounded network). Returns what grid_sensitivity needs."""
    ref = [model(t[None]) for t in times]

    def change():
        return sum(((model(t[None]) - r) ** 2).mean().item() for t, r in zip(times, ref)) / len(ref)
    table = {}
    for name, p in model.named_parameters():
        keep, span, rows = p.detach().clone(), max((p.max() - p.min()).item(), 1e-9), []
        for levels in (2048, 512, 128, 64, 32, 16, 8, 4, 2):
            grid = {name: _zero_grid(keep, span / levels)}
            p.copy_(round_to_grid(0, grid, name, keep))
            err = max(change(), 1e-14, rows[-1][1] if rows else 0.0)      # never decreasing
            rows.append((grid[name][1].item(), err))
        p.copy_(keep)
        table[name] = rows
    return {"table": table, "change": change}


@torch.no_grad()
def grid_sensitivity(model, sens, target_mse):
    """One step per tensor, so that every weight adds about the same picture error and the
    whole rounded network adds `target_mse`. Checked on the real picture, not estimated."""
    total, steps = sum(p.numel() for p in model.parameters()), {}
    for name, p in model.named_parameters():
        x = np.log([e for _, e in sens["table"][name]])
        y = np.log([s for s, _ in sens["table"][name]])
        x = x + 1e-9 * np.arange(len(x))
        steps[name] = math.exp(np.interp(math.log(target_mse * p.numel() / total), x, y))
    keep = {name: p.detach().clone() for name, p in model.named_parameters()}
    lo, hi, grid = math.log(0.25), math.log(4.0), None
    for _ in range(8):                                       # scale all steps to hit the target
        mid = (lo + hi) / 2
        trial = {name: _zero_grid(keep[name], steps[name] * math.exp(mid)) for name in steps}
        for name, p in model.named_parameters():
            p.copy_(round_to_grid(0, trial, name, keep[name]))
        if sens["change"]() <= target_mse:
            lo, grid = mid, trial
        else:
            hi = mid
    for name, p in model.named_parameters():
        p.copy_(keep[name])
    if grid is None:
        grid = {name: _zero_grid(keep[name], steps[name] * 0.25) for name in steps}
    return SCHEMES["sensitivity"], grid


def round_to_grid(sid, grid, name, p):
    """Rounded weights (same shape as p); gradients pass straight through the rounding."""
    lo, step, levels = grid[name]
    lo, step = lo.to(p.device)[:, None], step.to(p.device)[:, None]
    g = grid_view(sid, p)
    q = torch.minimum(torch.maximum((g - lo) / step, torch.zeros_like(lo)), torch.full_like(lo, levels))
    q = q + (torch.round(q) - q).detach()
    return (lo + q * step).reshape(p.shape)


# ---------------------------------------------------------------- the file ------------
def encode(model, sid, grid, n_frames, width, mlp_hidden):
    flags, table, symbols = [], [], []
    for name, p in model.named_parameters():
        lo, step, levels = grid[name]
        g = grid_view(sid, p.detach().float().cpu())
        q = torch.round((g - lo[:, None]) / step[:, None]).clamp(0, levels).numpy().astype(np.uint16)
        kind = np.float16 if is_grouped(sid, p) else np.float32
        table.append(np.stack([lo.numpy(), step.numpy()], 1).astype(kind).tobytes())
        flags.append(int(levels > 255))
        if levels > 255:                             # high bytes first, they compress well
            symbols.append((q >> 8).astype(np.uint8).tobytes())
        symbols.append((q & 255).astype(np.uint8).tobytes())
    head = MAGIC + struct.pack(HEAD, VERSION, sid, width, mlp_hidden, n_frames)
    return head + bytes(flags) + b"".join(table) + lzma.compress(b"".join(symbols), format=lzma.FORMAT_RAW, filters=FILTERS)


def decode(data, device="cpu"):
    """File content -> (network ready to draw frames, number of frames)."""
    if data[:4] != MAGIC or data[4] != VERSION:
        raise ValueError("Not a version 2 B11 video file.")
    _, sid, width, mlp_hidden, n_frames = struct.unpack_from(HEAD, data, 4)
    model, off, grids = TinyNeRV(width, mlp_hidden), 4 + struct.calcsize(HEAD), []
    params = [p for _, p in model.named_parameters()]
    flags = data[off:off + len(params)]
    off += len(params)
    for p in params:
        kind, groups = (np.float16, p.shape[0]) if is_grouped(sid, p) else (np.float32, 1)
        size = groups * 2 * np.dtype(kind).itemsize
        grids.append(np.frombuffer(data, kind, groups * 2, off).reshape(groups, 2).astype(np.float32))
        off += size
    symbols = np.frombuffer(lzma.decompress(data[off:], format=lzma.FORMAT_RAW, filters=FILTERS), np.uint8)
    if len(symbols) != sum(p.numel() * (1 + f) for p, f in zip(params, flags)):
        raise ValueError("The file is damaged: wrong number of weights.")
    i = 0
    with torch.no_grad():
        for p, g, wide in zip(params, grids, flags):
            q = np.zeros(p.numel(), np.float32)
            for _ in range(1 + wide):
                q = q * 256 + symbols[i:i + p.numel()]
                i += p.numel()
            p.copy_(torch.from_numpy(g[:, :1] + q.reshape(len(g), -1) * g[:, 1:]).reshape(p.shape))
    return model.to(device).eval(), n_frames
