#!/usr/bin/env python3
"""
B11 - Milestone 3: all final experiments, in one resumable command.

  python m3_run.py --quick      check that everything works (a few minutes)
  python m3_run.py              the full run (about 3 to 3.5 hours on an RTX A2000 laptop)

Steps (finished parts are skipped when the script is started again):
  baseline  x264 and x265 at fixed bitrates (two-pass) and x264 at fixed quality (CRF)
  train     4 network sizes per clip (600 epochs, 32-bit weights are kept), then the
            1,200-epoch ablation and two extra random seeds for the 100k network
  rounding  three ways of rounding the weights at several precisions
  finetune  100 more epochs with the rounding switched on, plus a control without it
  speed     decoding on the GPU and on the CPU, next to x264 and x265 on the CPU
  report    BD-rate, charts, still frames, demo videos, m3_summary.json
  zip       M3_results.zip with everything needed for the final report
Run single steps with, for example:  python m3_run.py --steps report zip

Needs data/<clip>/reference.yuv from prepare_uvg_x264.py. Writes to results_m3/.
"""
import argparse
import csv
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.func import functional_call

import b11_bitstream as bs
from m2_codec import (FPS, H, W, encode_weights, environment, frame_times, pick_config, render,
                      rgb_to_yuv_file, train)
from overfit_test import TinyNeRV, find_ffmpeg, load_frames, pick_device
from prepare_uvg_x264 import psnr as yuv_psnr, raw_input_args

STEPS = ["baseline", "train", "rounding", "finetune", "speed", "report", "zip"]
CODECS = {   # name: (encoder, file type, preset, tuning, label)
    "x264_crf": ("libx264", "h264", "medium", None, "x264 medium, CRF"),
    "x264_medium": ("libx264", "h264", "medium", None, "x264 medium, two-pass"),
    "x264_best": ("libx264", "h264", "veryslow", "psnr", "x264 veryslow, PSNR-tuned"),
    "x265_medium": ("libx265", "hevc", "medium", None, "x265 medium, two-pass"),
    "x265_best": ("libx265", "hevc", "veryslow", "psnr", "x265 veryslow, PSNR-tuned"),
}
EXT = {"h264": ".264", "hevc": ".hevc"}
ZOOM = {"HoneyBee": (240, 135), "Jockey": (560, 40)}         # x, y of the enlarged area
FT_ALPHA = 0.3                                               # rounding noise / training error


# ---------------------------------------------------------------- small helpers --------
def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)                                        # never leaves a half-written file


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def call(cmd, cwd=None):
    t0 = time.perf_counter()
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", cwd=cwd)
    if p.returncode:
        raise RuntimeError("Command failed:\n" + " ".join(map(str, cmd)) + "\n" + p.stderr[-1500:])
    return p.stderr, time.perf_counter() - t0


def measure(ff, source, ref):
    """Quality of a video (ffmpeg input arguments) against the reference clip: PSNR with the
    same function as in M1 and M2, and SSIM as a second metric."""
    y, yuv = yuv_psnr(ff, source, ref, SimpleNamespace(width=W, height=H, fps_out=FPS))
    err, _ = call([ff, "-hide_banner", *source, *raw_input_args(W, H, FPS), "-i", ref,
                   "-lavfi", "[0:v][1:v]ssim", "-f", "null", "-"])
    return {"psnr_y": round(y, 3), "psnr_yuv": round(yuv, 3),
            "ssim": float(re.search(r"SSIM.*All:([\d.]+)", err).group(1))}


def score_file(ff, data, ref, device, tmp):
    """Decode a .b11 file (its bytes) and measure it. Only the file is used."""
    model, n = bs.decode(data, device)
    rgb_to_yuv_file(ff, render(model, n, device), tmp)
    q = measure(ff, [*raw_input_args(W, H, FPS), "-i", tmp], ref)
    tmp.unlink(missing_ok=True)
    return {"bytes": len(data), "kbps": round(len(data) * 8 / (n / FPS) / 1000, 2), **q}


def clip_frames(clip, a):
    ref = a.data / clip / "reference.yuv"
    return load_frames(ref, W, H, ref.stat().st_size // (W * H * 3 // 2)).to(a.device)


@torch.no_grad()
def picture_mse(model, frames):
    t = frame_times(len(frames)).to(frames.device)
    return sum(((model(t[i:i + 1]) - frames[i:i + 1]) ** 2).mean().item() for i in range(len(frames))) / len(frames)


def run_dir(clip, run, a):
    size, epochs, seed = run
    return a.out / "runs" / clip / f"p{size}_e{epochs}_s{seed}"


def load_run(clip, run, a):
    w, h, _ = pick_config(run[0])
    model = TinyNeRV(w, h)
    model.load_state_dict(torch.load(run_dir(clip, run, a) / "weights_32bit.pt", map_location="cpu", weights_only=True))
    return model.to(a.device), w, h


# ---------------------------------------------------------------- baseline -------------
def encode_baseline(ff, name, ref, dst, tmp, target=None, crf=None):
    """One x264/x265 encode. The encoder's settings text (about 700 bytes in x264) is removed
    from the stream, so the file holds only video. Returns encoding seconds."""
    enc, kind, preset, tune, _ = CODECS[name]
    base = [ff, "-y", "-hide_banner", "-loglevel", "error", *raw_input_args(W, H, FPS), "-i", ref.resolve(),
            "-c:v", enc, "-preset", preset, "-pix_fmt", "yuv420p", *(["-tune", tune] if tune else [])]
    clean = ["-bsf:v", "filter_units=remove_types=6"] if enc == "libx264" else []
    if crf is not None:
        return call([*base, "-crf", crf, *clean, "-f", kind, dst.resolve()], cwd=tmp)[1]

    def pass_args(i):
        if enc == "libx264":
            return ["-pass", i, "-passlogfile", "x264pass"]
        return ["-x265-params", f"pass={i}:stats=x265pass.log:info=0:log-level=none"]
    s1 = call([*base, "-b:v", f"{target}k", *pass_args(1), "-f", "null", "-"], cwd=tmp)[1]
    return s1 + call([*base, "-b:v", f"{target}k", *pass_args(2), *clean, "-f", kind, dst.resolve()], cwd=tmp)[1]


def step_baseline(a):
    for clip in a.clips:
        d = a.out / "baseline" / clip
        d.mkdir(parents=True, exist_ok=True)
        rows = load_json(d / "rows.json") or []
        done = {(r["codec"], r["setting"]) for r in rows}
        ref = a.data / clip / "reference.yuv"
        n = ref.stat().st_size // (W * H * 3 // 2)
        for name in CODECS:
            for setting in (a.crfs if name == "x264_crf" else a.targets):
                if (name, setting) in done:
                    continue
                dst = d / f"{name}_{setting}{EXT[CODECS[name][1]]}"
                with tempfile.TemporaryDirectory() as tmp:
                    s = encode_baseline(a.ff, name, ref, dst, tmp, **({"crf": setting} if name == "x264_crf" else {"target": setting}))
                size = dst.stat().st_size
                r = {"clip": clip, "codec": name, "setting": setting, "bytes": size,
                     "kbps": round(size * 8 / (n / FPS) / 1000, 2),
                     **measure(a.ff, ["-r", str(FPS), "-i", dst], ref), "encode_s": round(s, 2)}
                rows.append(r)
                save_json(d / "rows.json", rows)
            got = sorted((r for r in rows if r["codec"] == name), key=lambda r: r["kbps"])
            print(f"  [{clip}] {CODECS[name][4]:<28} {len(got):>2} points, {got[0]['kbps']:.0f} to {got[-1]['kbps']:.0f} kbps, "
                  f"{got[0]['psnr_yuv']:.1f} to {got[-1]['psnr_yuv']:.1f} dB")


# ---------------------------------------------------------------- training -------------
def step_train(a):
    todo = [(c, r) for group in a.groups for c in a.clips for r in group
            if not (run_dir(c, r, a) / "metrics.json").exists()]
    print(f"  {len(todo)} training run(s) to do")
    loaded, frames = None, None
    for i, (clip, run) in enumerate(todo, 1):
        if loaded != clip:
            frames, loaded = None, clip
            frames = clip_frames(clip, a)
        size, epochs, seed = run
        w, h, params = pick_config(size)
        d = run_dir(clip, run, a)
        d.mkdir(parents=True, exist_ok=True)
        print(f"  run {i}/{len(todo)}: {clip}, {params:,} parameters, {epochs} epochs, seed {seed}")
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = TinyNeRV(w, h).to(a.device)
        s = train(model, frames, epochs, 2e-3, 2, a.device, d / "train_log.csv", f"{clip} {params / 1000:.0f}k")
        model.eval()
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, d / "weights_32bit.pt")
        rgb_to_yuv_file(a.ff, render(model, len(frames), a.device), d / "tmp.yuv")
        q = measure(a.ff, [*raw_input_args(W, H, FPS), "-i", d / "tmp.yuv"], a.data / clip / "reference.yuv")
        (d / "tmp.yuv").unlink(missing_ok=True)
        save_json(d / "metrics.json", {"clip": clip, "size": size, "params": params, "width": w, "mlp_hidden": h,
                                       "epochs": epochs, "seed": seed, "train_s": round(s, 1),
                                       "mse_rgb": picture_mse(model, frames), "unrounded": q})
        print(f"    32-bit network: {q['psnr_yuv']:.2f} dB, trained in {s / 60:.1f} min")


# ---------------------------------------------------------------- rounding -------------
def step_rounding(a):
    for clip in a.clips:
        frames, ref = None, a.data / clip / "reference.yuv"
        for run in [r for g in a.groups for r in g]:
            d = run_dir(clip, run, a)
            if (d / "rounding.json").exists():
                continue
            frames = clip_frames(clip, a) if frames is None else frames
            model, w, h = load_run(clip, run, a)
            n, mse = len(frames), load_json(d / "metrics.json")["mse_rgb"]
            t = frame_times(n).to(a.device)
            sens = bs.measure_sensitivity(model, t[:: max(1, n // 15)])
            grids = [("tensor", b, bs.grid_uniform(model, b, "tensor")) for b in a.bits]
            grids += [("channel", b, bs.grid_uniform(model, b, "channel")) for b in a.bits]
            grids += [("sensitivity", x, bs.grid_sensitivity(model, sens, x * mse)) for x in a.alphas]
            rows = []
            for scheme, level, (sid, grid) in grids:
                data = bs.encode(model, sid, grid, n, w, h)
                row = {"scheme": scheme, "level": level, **score_file(a.ff, data, ref, a.device, d / "tmp.yuv")}
                if scheme == "tensor" and level in (6, 8):      # file size with the M2 format
                    old = len(encode_weights(model, level, w, h, n))
                    row["kbps_m2_format"] = round(old * 8 / (n / FPS) / 1000, 2)
                    (d / f"video_{level}bit.b11").write_bytes(data)
                if scheme == "sensitivity" and level == FT_ALPHA:
                    (d / "video_sensitivity.b11").write_bytes(data)
                rows.append(row)
            save_json(d / "rounding.json", rows)
            best = {(r["scheme"], r["level"]): r for r in rows}
            r8, rs = best[("tensor", 8)], best[("sensitivity", FT_ALPHA)]
            print(f"  [{clip}] {d.name}: 8-bit {r8['kbps']:.0f} kbps {r8['psnr_yuv']:.2f} dB | "
                  f"sensitivity {rs['kbps']:.0f} kbps {rs['psnr_yuv']:.2f} dB")


# ---------------------------------------------------------------- fine-tuning ----------
def finetune(model, frames, rounding, epochs, lr=1e-3, batch=2, seed=0):
    """Short training that sees the rounded weights (straight-through gradients).
    rounding=None is the control: the same extra training without rounding."""
    n, dev = len(frames), frames.device
    t = frame_times(n).to(dev)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.perf_counter()
    for e in range(epochs):
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * e / epochs))
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            if rounding is None:
                pred = model(t[idx])
            else:
                rounded = {k: bs.round_to_grid(*rounding, k, p) for k, p in model.named_parameters()}
                pred = functional_call(model, rounded, (t[idx],))
            loss = ((pred - frames[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - t0


def step_finetune(a):
    for clip in a.clips:
        frames, ref = None, a.data / clip / "reference.yuv"
        for run in a.groups[0]:
            d = run_dir(clip, run, a)
            rows = load_json(d / "finetune.json") or []
            kinds = ["sensitivity"] + (["tensor6", "control"] if run[0] == a.main_size else [])
            for kind in kinds:
                if any(r["kind"] == kind for r in rows):
                    continue
                frames = clip_frames(clip, a) if frames is None else frames
                model, w, h = load_run(clip, run, a)
                n, mse = len(frames), load_json(d / "metrics.json")["mse_rgb"]
                if kind == "sensitivity":
                    t = frame_times(n).to(a.device)
                    rounding = bs.grid_sensitivity(model, bs.measure_sensitivity(model, t[:: max(1, n // 15)]), FT_ALPHA * mse)
                else:
                    rounding = bs.grid_uniform(model, 6, "tensor") if kind == "tensor6" else None
                s = finetune(model, frames, rounding, a.ft_epochs)
                row = {"kind": kind, "finetune_s": round(s, 1)}
                if rounding is None:
                    rgb_to_yuv_file(a.ff, render(model.eval(), n, a.device), d / "tmp.yuv")
                    row.update(measure(a.ff, [*raw_input_args(W, H, FPS), "-i", d / "tmp.yuv"], ref))
                    (d / "tmp.yuv").unlink(missing_ok=True)
                else:
                    data = bs.encode(model, *rounding, n, w, h)
                    (d / f"video_{kind}_finetuned.b11").write_bytes(data)
                    row.update(score_file(a.ff, data, ref, a.device, d / "tmp.yuv"))
                rows.append(row)
                save_json(d / "finetune.json", rows)
                rate = f"{row['kbps']:.0f} kbps, " if "kbps" in row else ""
                print(f"  [{clip}] {d.name} {kind}: {rate}{row['psnr_yuv']:.2f} dB ({s / 60:.1f} min)")


# ---------------------------------------------------------------- speed ----------------
def decode_speed(path, device, repeats=5):
    """(seconds to load the file, frames per second) after drawing the clip once as warm-up."""
    data = path.read_bytes()
    bs.decode(data, device)                                  # starts the GPU before timing
    t0 = time.perf_counter()
    model, n = bs.decode(data, device)
    load = time.perf_counter() - t0
    render(model, n, device)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        render(model, n, device)
        times.append(time.perf_counter() - t0)
    return round(load, 4), round(n / statistics.median(times), 1)


def ffmpeg_decode_speed(ff, path, n, copies=100):
    """Frames per second of ffmpeg's CPU decoder. A stream of 100 copies is timed against one
    copy, so that ffmpeg's start-up time cancels out."""
    with tempfile.TemporaryDirectory() as tmp:
        many = Path(tmp) / ("many" + path.suffix)
        many.write_bytes(path.read_bytes() * copies)
        t = [min(call([ff, "-hide_banner", "-i", p, "-f", "null", "-"])[1] for _ in range(3)) for p in (path, many)]
    return round(n * (copies - 1) / max(t[1] - t[0], 1e-3), 1)


def step_speed(a):
    f = a.out / "speed.json"
    rows = [r for r in load_json(f) or [] if r.get("method") == 2]      # older timings are redone
    done = {(r["clip"], r["what"], r["device"]) for r in rows}
    targets = [t for t in a.targets if t in (80, 220, 650)] or a.targets[:1]
    for clip in a.clips:
        n = (a.data / clip / "reference.yuv").stat().st_size // (W * H * 3 // 2)
        for run in a.groups[0]:
            path = run_dir(clip, run, a) / "video_sensitivity_finetuned.b11"
            for dev in dict.fromkeys([a.device, torch.device("cpu")]):
                key = (clip, str(pick_config(run[0])[2]), dev.type)
                if key not in done:
                    load, fps = decode_speed(path, dev)
                    rows.append(dict(zip(("clip", "what", "device"), key), load_s=load, fps=fps, method=2))
        for name in ("x264_medium", "x265_medium"):
            for target in targets:
                key = (clip, f"{name}_{target}", "cpu")
                if key not in done:
                    path = a.out / "baseline" / clip / f"{name}_{target}{EXT[CODECS[name][1]]}"
                    rows.append(dict(zip(("clip", "what", "device"), key), fps=ffmpeg_decode_speed(a.ff, path, n), method=2))
        save_json(f, rows)
        mine = [r for r in rows if r["clip"] == clip and not r["what"].startswith("x26")]
        for dev in dict.fromkeys(r["device"] for r in mine):
            print(f"  [{clip}] ours on {dev}: " + ", ".join(f"{int(r['what']) // 1000}k {r['fps']:.0f} fps" for r in mine if r["device"] == dev))
        for name in ("x264", "x265"):
            v = [r["fps"] for r in rows if r["clip"] == clip and r["what"].startswith(name)]
            print(f"  [{clip}] {name} on cpu: {min(v):.0f} to {max(v):.0f} fps")


# ---------------------------------------------------------------- BD-rate --------------
def rising(points):
    """Points (kbps, psnr) sorted by bitrate, keeping only those that improve on all before."""
    out = []
    for k, q in sorted(points):
        if not out or q > out[-1][1] + 1e-6:
            out.append((k, q))
    return out


def pchip(x, y, xs):
    """Monotone cubic interpolation (Fritsch-Carlson), the usual choice for BD-rate."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    m = np.zeros_like(x)
    for i in range(1, len(x) - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

    def end(h0, h1, d0, d1):
        v = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if v * d0 <= 0:
            return 0.0
        return 3 * d0 if d0 * d1 <= 0 and abs(v) > 3 * abs(d0) else v
    if len(x) == 2:
        m[:] = d[0]
    else:
        m[0], m[-1] = end(h[0], h[1], d[0], d[1]), end(h[-1], h[-2], d[-1], d[-2])
    i = np.clip(np.searchsorted(x, xs) - 1, 0, len(h) - 1)
    s = (xs - x[i]) / h[i]
    return ((1 + 2 * s) * (1 - s) ** 2 * y[i] + s * (1 - s) ** 2 * h[i] * m[i]
            + s * s * (3 - 2 * s) * y[i + 1] + s * s * (s - 1) * h[i] * m[i + 1])


def bd_rate(anchor, test):
    """Average bitrate difference (%) of `test` against `anchor` at equal PSNR, over the PSNR
    range both curves cover. Positive: test needs more bits. None if they hardly overlap."""
    p, q = rising(anchor), rising(test)
    if len(p) < 3 or len(q) < 3:
        return None
    lo, hi = max(p[0][1], q[0][1]), min(p[-1][1], q[-1][1])
    if hi - lo < 0.5:
        return None
    xs = np.linspace(lo, hi, 1001)
    diff = [pchip([v for _, v in c], [math.log(k) for k, _ in c], xs) for c in (q, p)]
    mean = float(np.mean(((diff[0] - diff[1])[1:] + (diff[0] - diff[1])[:-1]) / 2))
    share = (hi - lo) / (q[-1][1] - q[0][1])
    return {"bd_rate": round(100 * (math.exp(mean) - 1), 1), "from_db": round(lo, 2), "to_db": round(hi, 2),
            "share_of_our_curve": round(share, 2)}


# ---------------------------------------------------------------- report ---------------
def gather(a):
    s = {"settings": {"epochs": a.epochs, "finetune_epochs": a.ft_epochs, "finetune_alpha": FT_ALPHA, "lr": 2e-3,
                      "batch": 2, "targets": a.targets, "crfs": a.crfs, "resolution": f"{W}x{H}", "fps": FPS},
         "environment": environment(a.ff, a.device), "codecs": {k: v[4] for k, v in CODECS.items()},
         "baseline": [], "runs": [], "speed": load_json(a.out / "speed.json") or [], "curves": {}, "bd_rate": {}}
    for clip in a.clips:
        s["baseline"] += load_json(a.out / "baseline" / clip / "rows.json") or []
        for g, name in zip(a.groups, ("main", "longer", "seeds")):
            for run in g:
                d = run_dir(clip, run, a)
                m = load_json(d / "metrics.json")
                if m:
                    s["runs"].append({**m, "group": name, "rounding": load_json(d / "rounding.json") or [],
                                      "finetune": load_json(d / "finetune.json") or []})
        c = {"m2": [], "8bit": [], "sensitivity": [], "final": []}
        for r in (r for r in s["runs"] if r["clip"] == clip and r["group"] == "main"):
            for q in r["rounding"]:
                if (q["scheme"], q["level"]) == ("tensor", 8):
                    c["m2"].append((q["kbps_m2_format"], q["psnr_yuv"]))
                    c["8bit"].append((q["kbps"], q["psnr_yuv"]))
                elif (q["scheme"], q["level"]) == ("sensitivity", FT_ALPHA):
                    c["sensitivity"].append((q["kbps"], q["psnr_yuv"]))
            c["final"] += [(q["kbps"], q["psnr_yuv"]) for q in r["finetune"] if q["kind"] == "sensitivity"]
        for name in CODECS:
            c[name] = [(r["kbps"], r["psnr_yuv"]) for r in s["baseline"] if r["clip"] == clip and r["codec"] == name]
        s["curves"][clip] = {k: sorted(v) for k, v in c.items()}
        s["bd_rate"][clip] = {o: {x: bd_rate(c[x], c[o]) for x in CODECS} for o in ("m2", "8bit", "sensitivity", "final")}
        s["bd_rate"][clip]["final"]["m2"] = bd_rate(c["m2"], c["final"])
    return s


def charts(a, s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    fig_dir = a.out / "figures"
    fig_dir.mkdir(exist_ok=True)

    def finish(ax, path, title, legend=True):
        ax.set_title(title)
        ax.grid(alpha=0.3, which="both")
        if legend:
            ax.legend(fontsize=8)
        ax.figure.tight_layout()
        ax.figure.savefig(path, dpi=150)
        plt.close(ax.figure)

    def rate_axis(ax):
        ax.set_xscale("log")
        ax.set_xticks([25, 50, 100, 200, 400, 800, 1600, 3200])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Bitrate (kbps, log scale)")
        ax.set_ylabel("YUV-PSNR 6:1:1 (dB)")

    look = {"x264_medium": ("o-", "#9A9890"), "x264_best": ("o-", "#3F3E3A"), "x265_medium": ("^-", "#85B7EB"),
            "x265_best": ("^-", "#185FA5"), "m2": ("s--", "#E8A48C"), "final": ("s-", "#D85A30")}
    names = {**s["codecs"], "m2": "Ours, M2 version (8-bit)", "final": "Ours, final"}
    for clip, c in s["curves"].items():
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for k, (style, color) in look.items():
            if c[k]:
                ax.plot(*zip(*rising(c[k])), style, color=color, label=names[k], ms=5)
                ax.plot(*zip(*c[k]), style[0], color=color, ms=5, alpha=0.35)      # every encode
        rate_axis(ax)
        ours = [p for k in ("m2", "final") for p in c[k]]
        if ours:
            ax.set_xlim(20, 1.6 * max(p[0] for p in ours))
            near = [q for k in look for b, q in c[k] if b <= 1.6 * max(p[0] for p in ours)]
            ax.set_ylim(max(min(p[1] for p in ours) - 4, min(near) - 0.5), max(near) + 0.7)
        finish(ax, fig_dir / f"rd_{clip}.png", f"Rate-distortion: {clip}")
        run = next((r for r in s["runs"] if r["clip"] == clip and r["group"] == "main" and r["size"] == a.main_size), None)
        if run and run["rounding"]:
            fig, ax = plt.subplots(figsize=(7, 4.6))
            for scheme, style, color in (("tensor", "s-", "#5F5E5A"), ("channel", "^-", "#378ADD"), ("sensitivity", "o-", "#D85A30")):
                pts = sorted((r["kbps"], r["psnr_yuv"], r["level"]) for r in run["rounding"] if r["scheme"] == scheme)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], style, color=color, ms=5, label=f"per {scheme}" if scheme != "sensitivity" else "by sensitivity")
            for r in run["finetune"]:
                if "kbps" in r:
                    ax.plot(r["kbps"], r["psnr_yuv"], "*", ms=13, color="#D85A30" if r["kind"] == "sensitivity" else "#5F5E5A",
                            label=f"after fine-tuning ({'by sensitivity' if r['kind'] == 'sensitivity' else '6-bit per tensor'})")
            ax.axhline(run["unrounded"]["psnr_yuv"], color="#888780", lw=1, ls=":", label="unrounded network")
            ax.set_xlabel("Bitrate (kbps)")
            ax.set_ylabel("YUV-PSNR 6:1:1 (dB)")
            finish(ax, fig_dir / f"rounding_{clip}.png", f"Rounding the weights: {clip}, {run['params'] / 1000:.0f}k network")


def decode_rgb(ff, path):
    raw = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-i", str(path), "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def demo(a, s):
    """2x2 comparison video and still images: original, x264, x265 and ours at a similar bitrate."""
    from PIL import Image, ImageDraw, ImageFont
    out = a.out / "demo"
    out.mkdir(exist_ok=True)
    font = ImageFont.load_default(size=22)
    picks = {}
    for clip in a.clips:
        d = run_dir(clip, a.groups[0][a.sizes.index(a.main_size)], a)
        row = next((r for r in load_json(d / "finetune.json") or [] if r["kind"] == "sensitivity"), None)
        if row is None:
            continue
        src = d / "video_sensitivity_finetuned.b11"
        (out / f"{clip}_ours.b11").write_bytes(src.read_bytes())
        model, n = bs.decode(src.read_bytes(), a.device)
        ref = a.data / clip / "reference.yuv"
        original = (load_frames(ref, W, H, n).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
        panels = [("original", "Original", original)]
        picks[clip] = {"ours": row}
        for name, short in (("x264_best", "x264"), ("x265_best", "x265")):
            near = min((r for r in s["baseline"] if r["clip"] == clip and r["codec"] == name),
                       key=lambda r: abs(math.log(r["kbps"] / row["kbps"])))
            picks[clip][short] = near
            path = a.out / "baseline" / clip / f"{name}_{near['setting']}{EXT[CODECS[name][1]]}"
            panels.append((short, f"{short} (veryslow)   {near['kbps']:.0f} kbps   {near['psnr_yuv']:.1f} dB", decode_rgb(a.ff, path)))
        panels.append(("ours", f"Ours   {row['kbps']:.0f} kbps   {row['psnr_yuv']:.1f} dB", render(model, n, a.device)))

        i, (zx, zy) = min(45, n - 1), ZOOM.get(clip, (240, 135))
        for key, _, video in panels:
            Image.fromarray(video[i]).save(out / f"{clip}_frame{i:03d}_{key}.png")
            Image.fromarray(video[i][zy:zy + 180, zx:zx + 320]).save(out / f"{clip}_frame{i:03d}_{key}_zoom.png")
        labels = []
        for _, text, _ in panels:
            bar = Image.new("RGB", (int(font.getlength(text)) + 24, 36), (20, 20, 20))
            ImageDraw.Draw(bar).text((12, 5), text, font=font, fill=(255, 255, 255))
            labels.append(np.asarray(bar))
        dst = out / f"{clip}_comparison.mp4"
        p = subprocess.Popen([a.ff, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", f"{2 * W}x{2 * H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                              "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
        for k in range(4 * n):                               # the 3 s clip, four times
            canvas = np.empty((2 * H, 2 * W, 3), np.uint8)
            for j, (_, _, video) in enumerate(panels):
                y, x = (j // 2) * H, (j % 2) * W
                canvas[y:y + H, x:x + W] = video[k % n]
                lab = labels[j]
                canvas[y + 10:y + 10 + lab.shape[0], x + 10:x + 10 + lab.shape[1]] = lab
            if k == i:
                Image.fromarray(canvas).save(out / f"{clip}_comparison.png")
            p.stdin.write(canvas.tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError("ffmpeg could not write the demo video")
        print(f"  demo video: {dst}")
    return picks


def step_report(a):
    s = gather(a)
    charts(a, s)
    s["demo"] = demo(a, s)
    save_json(a.out / "m3_summary.json", s)
    with open(a.out / "baseline.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(s["baseline"][0]))
        w.writeheader()
        w.writerows(s["baseline"])
    pins = s["environment"]["packages"]
    (a.out / "requirements_used.txt").write_text("".join(f"{k}=={v}\n" for k, v in pins.items()))

    print("\n================ RESULTS ================")
    for clip in a.clips:
        print(f"\n{clip}: final codec" + " " * 6 + "(kbps, dB)   " + "   ".join(f"{k:.0f}, {q:.2f}" for k, q in s["curves"][clip]["final"]))
        print("  average bitrate difference at equal quality (BD-rate; minus = ours needs fewer bits)")
        for x in CODECS:
            v = s["bd_rate"][clip]["final"][x]
            print(f"    against {CODECS[x][4]:<28}" + (f"{v['bd_rate']:+7.1f} %   ({v['from_db']:.1f} to {v['to_db']:.1f} dB)" if v else "   curves do not overlap enough"))
        v = s["bd_rate"][clip]["final"]["m2"]
        print(f"    against {'our M2 version':<28}" + (f"{v['bd_rate']:+7.1f} %" if v else "   -"))
        for size, name in ((r[0], "longer") for r in a.groups[1]):
            q = {r["group"]: r["unrounded"]["psnr_yuv"] for r in s["runs"] if r["clip"] == clip and r["size"] == size and r["seed"] == 0}
            if {"main", "longer"} <= q.keys():
                print(f"  training twice as long, {pick_config(size)[2] // 1000}k: {q['main']:.2f} -> {q['longer']:.2f} dB")
        v = [r["unrounded"]["psnr_yuv"] for r in s["runs"] if r["clip"] == clip and r["size"] == a.main_size and r["epochs"] == a.epochs]
        if len(v) > 1:
            print(f"  {len(v)} random seeds, {pick_config(a.main_size)[2] // 1000}k: {statistics.mean(v):.2f} dB, standard deviation {statistics.stdev(v):.2f}")


def step_zip(a):
    dst = Path("M3_quick_results.zip" if a.quick else "M3_results.zip")
    skip = {".yuv", ".mp4", ".264", ".hevc", ".tmp"}
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(a.out.rglob("*")):
            if f.is_file() and f.suffix not in skip:
                z.write(f, f.as_posix())
    print(f"  {dst.resolve()} ({dst.stat().st_size / 1e6:.1f} MB)")


# ---------------------------------------------------------------- main -----------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="short test of every step (results mean nothing)")
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS)
    ap.add_argument("--clips", nargs="+", default=["HoneyBee", "Jockey"])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    a = ap.parse_args()

    a.out = a.out or Path("results_m3_quick" if a.quick else "results_m3")
    a.epochs, a.ft_epochs, a.main_size = (3, 2, 25000) if a.quick else (600, 100, 100000)
    a.sizes = [25000] if a.quick else [25000, 50000, 100000, 200000]
    a.targets = [60, 120, 220, 450] if a.quick else [25, 40, 56, 80, 110, 160, 220, 320, 450, 650]
    a.crfs = [28, 43] if a.quick else [18, 23, 28, 33, 38, 43, 46, 49, 51]
    a.bits = [8, 6] if a.quick else [8, 7, 6, 5, 4]
    a.alphas = [FT_ALPHA] if a.quick else [0.03, 0.1, FT_ALPHA, 1.0]
    a.groups = [[(s, a.epochs, 0) for s in a.sizes],
                [(s, 2 * a.epochs, 0) for s in a.sizes if s >= a.main_size],
                [(a.main_size, a.epochs, s) for s in ([1] if a.quick else [1, 2])]]
    missing = [c for c in a.clips if not (a.data / c / "reference.yuv").exists()]
    if missing:
        raise SystemExit("Missing " + ", ".join(str(a.data / c / "reference.yuv") for c in missing)
                         + ". Run this from the project folder, next to the data folder.")
    a.out.mkdir(parents=True, exist_ok=True)
    a.ff, a.device = find_ffmpeg(), pick_device(a.device)
    if a.device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"Device: cuda ({torch.cuda.get_device_name(0)})")
    else:
        print(f"Device: {a.device.type}. WARNING: without an NVIDIA GPU the full run takes days.")
    encoders = subprocess.run([a.ff, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    if "libx265" not in encoders:
        raise SystemExit("This ffmpeg has no libx265. Install a build that includes it (for example from gyan.dev).")
    if sys.platform == "win32":                              # keep the laptop awake while this runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    start = time.perf_counter()
    for name in STEPS:
        if name in a.steps:
            print(f"\n[{name}]")
            globals()[f"step_{name}"](a)
            print(f"  ({(time.perf_counter() - start) / 60:.0f} min since start)")
    print("\nAll steps finished." if a.steps == STEPS else "\nDone.")


if __name__ == "__main__":
    main()
