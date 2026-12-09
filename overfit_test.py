#!/usr/bin/env python3
"""
B11 - Milestone 1 feasibility test

Trains a small NeRV-style network to memorize the first few frames of a
prepared clip, then reports:
  * number of parameters and the bitrate it would cost at 8 bits per weight,
  * time per training epoch and total training time,
  * PSNR (RGB) of the memorized frames,
  * a side-by-side image: original vs. network output.

Input: the reference.yuv made by prepare_uvg_x264.py (960x540, 30 fps, YUV 4:2:0).

Examples:
  python overfit_test.py data/HoneyBee/reference.yuv --width 16      # bigger model

m1_feasibility.py uses the functions in this file to fill the M1 report.

Requires: pip install torch numpy pillow   (and ffmpeg, as for the first script)
"""
import argparse
import math
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------- data ------
def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg not found. Install it, or run: pip install imageio-ffmpeg")


def load_frames(path, w, h, n):
    """Read the first n frames of a raw yuv420p file and convert them to RGB with ffmpeg."""
    cmd = [find_ffmpeg(), "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-i", str(path),
           "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    if len(frames) < n:
        print(f"Note: clip only has {len(frames)} frames, using all of them.")
    # (N, H, W, 3) uint8  ->  (N, 3, H, W) float in [0, 1]
    return torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float() / 255.0


# ---------------------------------------------------------------- model -----
class PositionalEncoding(nn.Module):
    """Turns one number t in [0,1] into sin/cos features at many frequencies (as in NeRV)."""
    def __init__(self, n_freqs=40, base=1.25):
        super().__init__()
        self.register_buffer("freqs", (base ** torch.arange(n_freqs)) * math.pi)

    def forward(self, t):                      # t: (B,)
        x = t[:, None] * self.freqs[None, :]
        return torch.cat([torch.sin(x), torch.cos(x)], dim=1)


class UpBlock(nn.Module):
    """Conv 3x3 -> PixelShuffle (enlarges the image by `scale`) -> GELU."""
    def __init__(self, c_in, c_out, scale):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out * scale * scale, 3, padding=1)
        self.shuffle = nn.PixelShuffle(scale)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.shuffle(self.conv(x)))


class TinyNeRV(nn.Module):
    """Frame index -> 9x16 feature map -> upsample x5, x3, x2, x2 -> 540x960 RGB."""
    def __init__(self, width=8, mlp_hidden=16, base_hw=(9, 16), scales=(5, 3, 2, 2)):
        super().__init__()
        self.base_hw = base_hw
        c0 = width * 2
        self.c0 = c0
        self.pe = PositionalEncoding()
        self.mlp = nn.Sequential(
            nn.Linear(80, mlp_hidden), nn.GELU(),
            nn.Linear(mlp_hidden, c0 * base_hw[0] * base_hw[1]), nn.GELU())
        chans = [c0] + [width] * len(scales)
        self.ups = nn.Sequential(*[UpBlock(chans[i], chans[i + 1], s) for i, s in enumerate(scales)])
        self.head = nn.Conv2d(width, 3, 3, padding=1)

    def forward(self, t):
        x = self.mlp(self.pe(t)).view(-1, self.c0, *self.base_hw)
        return torch.sigmoid(self.head(self.ups(x)))


# ---------------------------------------------------------------- helpers ---
def psnr(a, b):
    mse = torch.mean((a - b) ** 2).item()
    return 10 * math.log10(1.0 / mse) if mse > 0 else float("inf")


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def train_and_eval(frames, fps=30, width=8, mlp_hidden=16, epochs=300, lr=2e-3, batch=2,
                   device="auto", seed=0, save_png=None, log=print):
    """Overfit TinyNeRV on `frames` (N,3,540,960) and return a dict of measurements."""
    torch.manual_seed(seed)
    dev = pick_device(device) if isinstance(device, str) else device
    n = len(frames)
    t = torch.linspace(0, 1, n) if n > 1 else torch.zeros(1)

    model = TinyNeRV(width, mlp_hidden).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    kbps = n_params * 8 / (n / fps) / 1000
    log(f"Device: {dev} | frames: {n} | parameters: {n_params:,} | "
        f"about {kbps:.0f} kbps at 8 bits/weight for {n / fps:.2f} s")

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.MSELoss()

    epoch_times = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        e0 = time.perf_counter()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            pred = model(t[idx].to(dev))
            loss = loss_fn(pred, frames[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        _sync(dev)
        epoch_times.append(time.perf_counter() - e0)
        if epoch == 1 or epoch % max(1, epochs // 10) == 0:
            log(f"  epoch {epoch:>4}/{epochs}  loss {loss.item():.5f}  "
                f"approx PSNR {10 * math.log10(1 / max(loss.item(), 1e-12)):5.2f} dB  "
                f"elapsed {time.perf_counter() - start:7.1f} s")
    train_s = time.perf_counter() - start
    # first epoch includes warm-up (e.g. GPU start), so use the median of the rest
    s_per_epoch = statistics.median(epoch_times[1:]) if len(epoch_times) > 1 else epoch_times[0]

    model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        outs = [model(t[i:i + 1].to(dev)).cpu() for i in range(n)]
        _sync(dev)
        dec_s = time.perf_counter() - t0
    recon_q = torch.round(torch.cat(outs) * 255) / 255   # as saved in 8-bit images

    if save_png:
        try:
            from PIL import Image
            Path(save_png).parent.mkdir(parents=True, exist_ok=True)
            pair = torch.cat([frames[0], recon_q[0]], dim=2)          # original | output
            img = (pair.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            Image.fromarray(img).save(save_png)
        except ImportError:
            log("(pillow not installed, skipping the comparison image)")
            save_png = None

    return {
        "device": str(dev), "frames": n, "epochs": epochs, "params": n_params,
        "kbps_8bit": round(kbps, 1), "train_s": round(train_s, 1),
        "s_per_epoch": round(s_per_epoch, 3), "decode_fps": round(n / dec_s, 1),
        "psnr_rgb": round(psnr(recon_q, frames), 2), "image": str(save_png) if save_png else None,
    }


# ---------------------------------------------------------------- main ------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("yuv", help="reference.yuv from prepare_uvg_x264.py")
    ap.add_argument("--fps", type=float, default=30, help="frame rate of the clip (default 30)")
    ap.add_argument("--frames", type=int, default=10, help="frames to memorize (default 10)")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=8, help="channel width; bigger = more parameters")
    ap.add_argument("--mlp-hidden", type=int, default=16)
    ap.add_argument("--batch", type=int, default=2, help="frames per step (lower it if you run out of memory)")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="overfit_test", help="folder for the comparison image")
    args = ap.parse_args()

    frames = load_frames(args.yuv, 960, 540, args.frames)
    r = train_and_eval(frames, args.fps, args.width, args.mlp_hidden, args.epochs, args.lr,
                       args.batch, args.device, args.seed,
                       save_png=Path(args.out) / "frame0_original_vs_output.png")

    print("\n================ RESULTS ================")
    print(f"Parameters          : {r['params']:,}")
    print(f"Approx. bitrate     : {r['kbps_8bit']:.0f} kbps at 8 bits/weight (before entropy coding)")
    print(f"Training time       : {r['train_s']:.1f} s total, {r['s_per_epoch']:.2f} s per epoch")
    print(f"Decoding speed      : {r['decode_fps']:.1f} frames per second")
    print(f"PSNR (RGB)          : {r['psnr_rgb']:.2f} dB")
    print("Note: RGB PSNR is for this quick test only. Final comparisons must use the")
    print("YUV-PSNR routine from prepare_uvg_x264.py, the same as for x264.")
    if r["image"]:
        print(f"Saved {r['image']} (left: original, right: network)")


if __name__ == "__main__":
    main()

