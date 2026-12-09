#!/usr/bin/env python3
"""
B11 - Milestone 2: the complete neural video codec, compared with x264.

For every clip and every network size it:
  1. ENCODES  - trains the network (frame number -> frame) on all frames of the clip;
  2. COMPRESSES - rounds every weight to 8 bits (and 6 bits), packs them into one file
                  (<run>/video_8bit.b11) and shrinks it further with LZMA (lossless);
  3. MEASURES - bitrate from the real file size: bits / clip duration;
  4. DECODES  - reads the file back, rebuilds the network and draws every frame;
  5. SCORES   - converts the frames to YUV 4:2:0 and computes PSNR against the same
                reference video with the SAME ffmpeg routine and 6:1:1 weighting used
                for the x264 baseline (imported from prepare_uvg_x264.py);
  6. TIMES    - encode time (training + compression) and decode time (load + draw).

Finished runs are skipped when you start the script again, so an interruption costs
at most the run that was in progress. After the runs it writes:
  results/m2_results.csv              one row per (clip, size, bits)
  results/rd_vs_x264_<clip>.png       the main chart: x264 and our codec together
  results/frames_<clip>.png           one frame: original / x264 / ours (+ zoom)
  results/training_curves_<clip>.png  PSNR during training, one line per size
  results/m2_summary.json             every number, settings and software versions
  results/requirements_used.txt       exact package versions (for requirements.txt)

Expected folder layout (made by prepare_uvg_x264.py in M1):
  data/HoneyBee/reference.yuv   data/HoneyBee/x264_crf*.264   data/results/x264_results.csv

Usage (from the folder that holds data/):
  python m2_codec.py --quick                  # 2-3 minute check that everything works
  python m2_codec.py --clips HoneyBee         # the real run for one clip
  python m2_codec.py --clips Jockey           # then the second clip
  python m2_codec.py --plots-only             # redraw charts from finished runs
"""
import argparse
import csv
import json
import lzma
import math
import platform
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from overfit_test import TinyNeRV, find_ffmpeg, load_frames, pick_device
from prepare_uvg_x264 import psnr as yuv_psnr, raw_input_args

W, H, FPS = 960, 540, 30
MAGIC = b"B11V"
FORMAT_VERSION = 1
LZMA_FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}]


# ---------------------------------------------------------------- model size --
def count_params(width, mlp_hidden):
    """Parameter count of TinyNeRV(width, mlp_hidden), without building it."""
    c0 = 2 * width
    mlp = 80 * mlp_hidden + mlp_hidden + mlp_hidden * c0 * 144 + c0 * 144
    ups = 0
    for c_in, s in ((c0, 5), (width, 3), (width, 2), (width, 2)):
        ups += c_in * width * s * s * 9 + width * s * s
    head = width * 3 * 9 + 3
    return mlp + ups + head


def pick_config(target):
    """Choose (width, mlp_hidden) whose parameter count is closest to `target`.
    mlp_hidden is kept between 1x and 3x the width (2x is preferred, as in M1)."""
    best = None
    for w in range(2, 49):
        for h in range(4, 3 * w + 1, 2):
            if h < w:
                continue
            p = count_params(w, h)
            err = abs(math.log(p / target))
            score = (0 if err < 0.05 else err, abs(h - 2 * w), err)   # within 5%: prefer h = 2w
            if best is None or score < best[0]:
                best = (score, w, h, p)
    return best[1], best[2], best[3]


# ---------------------------------------------------------------- bitstream ---
def _pack(values, bits):
    """uint8 values (< 2**bits) -> tightly packed bytes, `bits` bits per value."""
    b = np.unpackbits(values.reshape(-1, 1), axis=1)[:, 8 - bits:]
    return np.packbits(b.reshape(-1)).tobytes()


def _unpack(buf, bits, n):
    b = np.unpackbits(np.frombuffer(buf, np.uint8))[: n * bits].reshape(n, bits)
    b = np.concatenate([np.zeros((n, 8 - bits), np.uint8), b], axis=1)
    return np.packbits(b, axis=1).reshape(-1)


def encode_weights(model, bits, width, mlp_hidden, n_frames):
    """Quantize every weight to `bits` bits (one min/step pair per tensor) and return the
    file content. Layout: magic | version | flags | header | per-tensor (min, step) | weights."""
    levels = 2 ** bits - 1
    table, codes = [], []
    for _, p in model.named_parameters():
        v = p.detach().float().cpu().numpy().ravel()
        lo, hi = float(v.min()), float(v.max())
        step = (hi - lo) / levels if hi > lo else 1.0
        q = np.clip(np.round((v - lo) / step), 0, levels).astype(np.uint8)
        table.append(struct.pack("<ff", lo, step))
        codes.append(q)
    header = struct.pack("<BHHH", bits, width, mlp_hidden, n_frames)
    body = header + b"".join(table) + _pack(np.concatenate(codes), bits)
    packed = lzma.compress(body, format=lzma.FORMAT_RAW, filters=LZMA_FILTERS)
    if len(packed) < len(body):
        return MAGIC + bytes([FORMAT_VERSION, 1]) + packed
    return MAGIC + bytes([FORMAT_VERSION, 0]) + body          # LZMA did not help: store as is


def decode_weights(data, device):
    """File content -> ready-to-run network (the decoder side)."""
    if data[:4] != MAGIC or data[4] != FORMAT_VERSION:
        raise ValueError("Not a B11 video file (or wrong version).")
    body = data[6:]
    if data[5] == 1:
        body = lzma.decompress(body, format=lzma.FORMAT_RAW, filters=LZMA_FILTERS)
    bits, width, mlp_hidden, n_frames = struct.unpack_from("<BHHH", body, 0)
    model = TinyNeRV(width, mlp_hidden)
    params = list(model.named_parameters())
    off = struct.calcsize("<BHHH")
    table = []
    for _ in params:
        table.append(struct.unpack_from("<ff", body, off))
        off += 8
    total = sum(p.numel() for _, p in params)
    q = _unpack(body[off:], bits, total)
    i = 0
    with torch.no_grad():
        for (_, p), (lo, step) in zip(params, table):
            n = p.numel()
            p.copy_(torch.from_numpy(lo + q[i:i + n].astype(np.float32) * step).view_as(p))
            i += n
    return model.to(device).eval(), n_frames


# ---------------------------------------------------------------- video I/O ---
def frame_times(n):
    return torch.linspace(0, 1, n) if n > 1 else torch.zeros(1)


@torch.no_grad()
def render(model, n, device):
    """Draw all n frames, one at a time as a player would. Returns uint8 (n, H, W, 3)."""
    t = frame_times(n)
    out = np.empty((n, H, W, 3), np.uint8)
    for i in range(n):
        img = model(t[i:i + 1].to(device))[0]
        out[i] = (img.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return out


def rgb_to_yuv_file(ff, rgb, path):
    """RGB frames -> raw YUV 4:2:0 file, with ffmpeg's default conversion
    (the same one load_frames used in the other direction)."""
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-f", "rawvideo", str(path)]
    subprocess.run(cmd, input=rgb.tobytes(), check=True)


def score(ff, rgb, ref, tmp_yuv, keep=False):
    """YUV-PSNR of RGB frames against the reference, exactly as for x264."""
    rgb_to_yuv_file(ff, rgb, tmp_yuv)
    args = SimpleNamespace(width=W, height=H, fps_out=FPS)
    y, yuv = yuv_psnr(ff, [*raw_input_args(W, H, FPS), "-i", str(tmp_yuv)], ref, args)
    if not keep:
        tmp_yuv.unlink(missing_ok=True)
    return y, yuv


def save_png(rgb, path):
    from PIL import Image
    Image.fromarray(rgb).save(path)


def timed_decode(path, device, repeats=3):
    """Decoder timing: read the file and rebuild the network once, run one warm-up frame
    (GPU start-up and kernel selection), then draw all frames `repeats` times and keep the
    median. Returns (frames, seconds) where seconds = loading + median drawing time."""
    if device.type == "cuda":
        torch.zeros(1, device=device)          # start the GPU before timing
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    model, n = decode_weights(Path(path).read_bytes(), device)
    load_s = time.perf_counter() - t0
    with torch.no_grad():
        model(frame_times(n)[:1].to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    times, rgb = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        rgb = render(model, n, device)
        times.append(time.perf_counter() - t0)
    return rgb, load_s + sorted(times)[len(times) // 2]


# ---------------------------------------------------------------- one run -----
def train(model, frames, epochs, lr, batch, device, log_path, label):
    """Overfit the network on the clip. Returns training seconds; writes a per-epoch log."""
    n = len(frames)
    t = frame_times(n).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    warm = max(1, epochs // 20)                      # short warm-up, then cosine decay
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: (e + 1) / warm if e < warm else 0.5 * (1 + math.cos(math.pi * (e - warm) / max(1, epochs - warm))))
    loss_fn = nn.MSELoss()
    log = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        total = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = loss_fn(model(t[idx]), frames[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        mse = total / n
        p = 10 * math.log10(1 / max(mse, 1e-12))
        log.append((epoch, mse, p, time.perf_counter() - start))
        if epoch == 3:
            eta = (time.perf_counter() - start) / 3 * epochs / 60
            print(f"    {label}: about {eta:.0f} min for {epochs} epochs")
        if epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            print(f"    {label}: epoch {epoch:>4}/{epochs}  training PSNR {p:5.2f} dB  "
                  f"({time.perf_counter() - start:6.0f} s)")
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "mse", "psnr_rgb_train", "seconds"])
        w.writerows(log)
    return time.perf_counter() - start


def run_one(clip, target, cfg, frames_dev, ref, ff, device, args, run_dir):
    width, mlp_hidden, n_params = cfg
    n = len(frames_dev)
    label = f"{clip} {n_params / 1000:.0f}k"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = TinyNeRV(width, mlp_hidden).to(device)
    assert sum(p.numel() for p in model.parameters()) == n_params

    train_s = train(model, frames_dev, args.epochs, args.lr, args.batch, device,
                    run_dir / "train_log.csv", label)
    model.eval()

    # quality of the uncompressed (32-bit) network, to see what rounding costs
    rgb_float = render(model, n, device)
    _, psnr_float = score(ff, rgb_float, ref, run_dir / "tmp.yuv")

    rows = []
    for bits in args.bits:
        t0 = time.perf_counter()
        data = encode_weights(model, bits, width, mlp_hidden, n)
        path = run_dir / f"video_{bits}bit.b11"
        path.write_bytes(data)
        encode_s = train_s + (time.perf_counter() - t0)

        # decoder: only the file is used from here on
        rgb, decode_s = timed_decode(path, device)

        y, yuv = score(ff, rgb, ref, run_dir / f"decoded_{bits}bit.yuv", keep=args.keep_yuv)
        if args.frame < n:
            save_png(rgb[args.frame], run_dir / f"frame{args.frame:03d}_{bits}bit.png")
        size = path.stat().st_size
        row = {
            "clip": clip, "target_params": target, "params": n_params, "width": width,
            "mlp_hidden": mlp_hidden, "epochs": args.epochs, "bits": bits, "file_bytes": size,
            "kbps": round(size * 8 / (n / FPS) / 1000, 2), "bpp": round(size * 8 / (W * H * n), 5),
            "psnr_y": round(y, 3), "psnr_yuv": round(yuv, 3), "psnr_yuv_32bit": round(psnr_float, 3),
            "train_s": round(train_s, 1), "encode_s": round(encode_s, 1),
            "decode_s": round(decode_s, 3), "decode_fps": round(n / decode_s, 1),
            "device": device.type, "seed": args.seed,
        }
        rows.append(row)
        print(f"    {label} {bits}-bit: {size / 1024:6.1f} KB  {row['kbps']:7.1f} kbps  "
              f"YUV-PSNR {yuv:5.2f} dB (32-bit network: {psnr_float:5.2f} dB)  "
              f"decode {row['decode_fps']:.0f} fps")
    (run_dir / "metrics.json").write_text(json.dumps(rows, indent=2))
    return rows


# ---------------------------------------------------------------- reporting ---
def collect(out):
    rows = []
    for m in sorted((out / "runs").glob("*/*/metrics.json")):
        rows += json.loads(m.read_text())
    return rows


def read_x264(path):
    if not path.exists():
        print(f"Note: {path} not found, charts will show only our codec.")
        return []
    with open(path) as f:
        return [{k: (float(v) if k not in ("clip",) else v) for k, v in r.items()} for r in csv.DictReader(f)]


def write_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_rd(clip, ours, x264, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xr = sorted((r for r in x264 if r["clip"] == clip), key=lambda r: r["kbps"])
    if xr:
        ax.plot([r["kbps"] for r in xr], [r["psnr_yuv"] for r in xr], "o-", color="#5F5E5A", label="x264")
        for r in xr:
            ax.annotate(f"CRF {int(r['crf'])}", (r["kbps"], r["psnr_yuv"]), fontsize=7,
                        textcoords="offset points", xytext=(4, -10), color="#5F5E5A")
    for bits, style, color in ((8, "s-", "#534AB7"), (6, "^--", "#D85A30")):
        rr = sorted((r for r in ours if r["clip"] == clip and r["bits"] == bits), key=lambda r: r["kbps"])
        if not rr:
            continue
        ax.plot([r["kbps"] for r in rr], [r["psnr_yuv"] for r in rr], style, color=color,
                label=f"Ours, {bits}-bit weights")
        for r in rr:
            ax.annotate(f"{r['params'] / 1000:.0f}k", (r["kbps"], r["psnr_yuv"]), fontsize=7,
                        textcoords="offset points", xytext=(4, 4), color=color)
    ax.set_xlabel("Bitrate (kbps)")
    ax.set_ylabel("YUV-PSNR 6:1:1 (dB)")
    ax.set_title(f"Rate–distortion: {clip}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training(clip, out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    logs = sorted((out / "runs" / clip).glob("*/train_log.csv"),
                  key=lambda p: int(p.parent.name.split("_")[0][1:]))
    if not logs:
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for log in logs:
        m = json.loads((log.parent / "metrics.json").read_text()) if (log.parent / "metrics.json").exists() else None
        with open(log) as f:
            data = list(csv.DictReader(f))
        label = f"{m[0]['params'] / 1000:.0f}k parameters" if m else log.parent.name
        ax.plot([int(d["epoch"]) for d in data], [float(d["psnr_rgb_train"]) for d in data], label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training PSNR, RGB (dB)")
    ax.set_title(f"Training progress: {clip}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def x264_frame(ff, stream, index):
    cmd = [ff, "-hide_banner", "-loglevel", "error", "-i", str(stream), "-vf", f"select=eq(n\\,{index})",
           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3) if len(raw) == W * H * 3 else None


def plot_frames(clip, ours, x264, data_dir, out, ff, index, path):
    """Same frame three ways (original / x264 / ours) at similar bitrates, with a zoomed crop."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    rr = sorted((r for r in ours if r["clip"] == clip and r["bits"] == 8), key=lambda r: r["params"])
    ref = data_dir / clip / "reference.yuv"
    if not rr or not ref.exists():
        return None
    pick = rr[len(rr) // 2]                                  # a middle-sized network
    png = out / "runs" / clip / f"p{pick['target_params']}_e{pick['epochs']}" / f"frame{index:03d}_8bit.png"
    if not png.exists():
        return None
    ours_img = np.array(Image.open(png).convert("RGB"))
    orig = (load_frames(ref, W, H, index + 1)[index].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    panels = [("Original", orig)]
    choice = {"ours": {k: pick[k] for k in ("params", "kbps", "psnr_yuv")}}
    xr = [r for r in x264 if r["clip"] == clip]
    if xr:
        near = min(xr, key=lambda r: abs(math.log(r["kbps"] / pick["kbps"])))
        img = x264_frame(ff, data_dir / clip / f"x264_crf{int(near['crf'])}.264", index)
        if img is not None:
            panels.append((f"x264 CRF {int(near['crf'])}: {near['kbps']:.0f} kbps, {near['psnr_yuv']:.1f} dB", img))
            choice["x264"] = {"crf": int(near["crf"]), "kbps": near["kbps"], "psnr_yuv": near["psnr_yuv"]}
    panels.append((f"Ours ({pick['params'] / 1000:.0f}k, 8-bit): {pick['kbps']:.0f} kbps, {pick['psnr_yuv']:.1f} dB",
                   ours_img))
    y0, x0, ch, cw = 135, 240, 180, 320                      # zoomed region (centre-left)
    fig, axes = plt.subplots(2, len(panels), figsize=(5.2 * len(panels), 6.2))
    for j, (title, img) in enumerate(panels):
        axes[0, j].imshow(img)
        axes[0, j].add_patch(plt.Rectangle((x0, y0), cw, ch, fill=False, color="yellow", lw=1.2))
        axes[0, j].set_title(title, fontsize=9)
        axes[1, j].imshow(img[y0:y0 + ch, x0:x0 + cw], interpolation="nearest")
        axes[1, j].set_title("zoom", fontsize=8)
        for a in axes[:, j]:
            a.axis("off")
    fig.suptitle(f"{clip}, frame {index}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return choice


def environment(ff, device):
    import importlib.metadata as md
    pkgs = {}
    for name in ("torch", "numpy", "pillow", "matplotlib", "imageio-ffmpeg"):
        try:
            pkgs[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    ffv = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    return {"python": platform.python_version(), "os": platform.platform(), "device": device.type,
            "gpu": gpu, "cuda": torch.version.cuda, "ffmpeg": ffv, "packages": pkgs}


def retime(out, device):
    """Re-measure decode speed for every finished run from its saved files (no retraining)."""
    for m in sorted((out / "runs").glob("*/*/metrics.json")):
        rows = json.loads(m.read_text())
        for r in rows:
            f = m.parent / f"video_{r['bits']}bit.b11"
            if not f.exists():
                continue
            rgb, s = timed_decode(f, device)
            n = len(rgb)
            r["decode_s"], r["decode_fps"] = round(s, 3), round(n / s, 1)
            print(f"  {r['clip']} {r['params']:,} {r['bits']}-bit: decode {r['decode_fps']:.0f} fps")
        m.write_text(json.dumps(rows, indent=2))


def report(out, data_dir, x264_csv, ff, device, args):
    rows = collect(out)
    if not rows:
        print("No finished runs yet.")
        return
    x264 = read_x264(x264_csv)
    write_csv(rows, out / "m2_results.csv")
    choices = {}
    for clip in sorted({r["clip"] for r in rows}):
        plot_rd(clip, rows, x264, out / f"rd_vs_x264_{clip}.png")
        plot_training(clip, out, out / f"training_curves_{clip}.png")
        c = plot_frames(clip, rows, x264, data_dir, out, ff, args.frame, out / f"frames_{clip}.png")
        if c:
            choices[clip] = c
    env = environment(ff, device)
    summary = {
        "settings": {"epochs": args.epochs, "sizes": args.sizes, "bits": args.bits, "lr": args.lr,
                     "batch": args.batch, "seed": args.seed, "frame_for_figure": args.frame,
                     "resolution": f"{W}x{H}", "fps": FPS},
        "environment": env,
        "results": rows,
        "x264": [r for r in x264 if r["clip"] in {q["clip"] for q in rows}],
        "frame_figure": choices,
    }
    (out / "m2_summary.json").write_text(json.dumps(summary, indent=2))
    (out / "requirements_used.txt").write_text(
        "".join(f"{k}=={v}\n" for k, v in env["packages"].items()))

    print("\n================ RESULTS ================")
    print(f"{'clip':<10}{'params':>9}{'bits':>6}{'KB':>8}{'kbps':>9}{'YUV-PSNR':>10}{'32-bit':>9}{'enc min':>9}{'dec fps':>9}")
    for r in sorted(rows, key=lambda r: (r["clip"], r["params"], -r["bits"])):
        print(f"{r['clip']:<10}{r['params']:>9,}{r['bits']:>6}{r['file_bytes'] / 1024:>8.1f}{r['kbps']:>9.1f}"
              f"{r['psnr_yuv']:>10.2f}{r['psnr_yuv_32bit']:>9.2f}{r['encode_s'] / 60:>9.1f}{r['decode_fps']:>9.0f}")
    print(f"\nWrote {out / 'm2_results.csv'}, charts and {out / 'm2_summary.json'}")


# ---------------------------------------------------------------- main --------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", default=["HoneyBee", "Jockey"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[25000, 50000, 100000, 200000],
                    help="target parameter counts (default 25k 50k 100k 200k)")
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--bits", nargs="+", type=int, default=[8, 6], choices=range(2, 9))
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--data", default="data", help="folder made by prepare_uvg_x264.py")
    ap.add_argument("--x264-csv", help="default: <data>/results/x264_results.csv")
    ap.add_argument("--out", help="results folder (default: results, or results_quick with --quick)")
    ap.add_argument("--frame", type=int, default=45, help="frame shown in the comparison figure")
    ap.add_argument("--keep-yuv", action="store_true", help="keep decoded .yuv files (70 MB each)")
    ap.add_argument("--quick", action="store_true", help="tiny test run: 1 size, 3 epochs, first clip")
    ap.add_argument("--plots-only", action="store_true", help="only redraw charts from finished runs")
    ap.add_argument("--retime", action="store_true",
                    help="re-measure decode speed of finished runs from their files, then redraw")
    args = ap.parse_args()

    if args.quick:
        args.sizes, args.epochs, args.clips = [25000], 3, args.clips[:1]
    data_dir = Path(args.data)
    out = Path(args.out or ("results_quick" if args.quick else "results"))
    x264_csv = Path(args.x264_csv) if args.x264_csv else data_dir / "results" / "x264_results.csv"
    out.mkdir(parents=True, exist_ok=True)
    ff = find_ffmpeg()
    device = pick_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True                # fixed frame size: let cuDNN pick fast kernels

    if args.retime:
        retime(out, device)
    if args.plots_only or args.retime:
        report(out, data_dir, x264_csv, ff, device, args)
        return

    if device.type == "cpu" and not args.quick:
        print("WARNING: running on the CPU. This will be very slow. If you have an NVIDIA GPU, install the")
        print("CUDA build of PyTorch (see README). Continuing in 10 seconds (Ctrl+C to stop)...")
        time.sleep(10)

    configs = {t: pick_config(t) for t in args.sizes}
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    for t, (w, h, p) in configs.items():
        print(f"  size {t:>7,}: width {w:>2}, MLP {h:>3} -> {p:,} parameters "
              f"(~{p * 8 * FPS / 90 / 1000:.0f} kbps at 8 bits for a 90-frame clip, before LZMA)")

    for clip in args.clips:
        ref = data_dir / clip / "reference.yuv"
        if not ref.exists():
            print(f"\n[{clip}] {ref} not found, skipping. Run prepare_uvg_x264.py first.")
            continue
        todo = [t for t in args.sizes
                if not (out / "runs" / clip / f"p{t}_e{args.epochs}" / "metrics.json").exists()]
        if not todo:
            print(f"\n[{clip}] all runs already finished.")
            continue
        frames = load_frames(ref, W, H, ref.stat().st_size // (W * H * 3 // 2))
        print(f"\n[{clip}] {len(frames)} frames loaded; {len(todo)} run(s) to do: "
              + ", ".join(f"{configs[t][2]:,}" for t in todo))
        frames_dev = frames.to(device)
        for t in args.sizes:
            run_dir = out / "runs" / clip / f"p{t}_e{args.epochs}"
            if (run_dir / "metrics.json").exists():
                print(f"  {clip} {configs[t][2]:,} parameters: already done, skipping")
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"  {clip} {configs[t][2]:,} parameters: training {args.epochs} epochs")
            run_one(clip, t, configs[t], frames_dev, ref, ff, device, args, run_dir)
        del frames_dev
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report(out, data_dir, x264_csv, ff, device, args)


if __name__ == "__main__":
    main()

