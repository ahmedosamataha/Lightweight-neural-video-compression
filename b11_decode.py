#!/usr/bin/env python3
"""
B11 - stand-alone decoder: turns a .b11 file back into a video.
It needs only the .b11 file (made by m2_codec.py or m3_run.py), nothing from the original clip.

  python b11_decode.py path/to/video.b11              # writes video.mp4 next to it
  python b11_decode.py path/to/video.b11 --play       # and opens it in the video player
  python b11_decode.py path/to/video.b11 --frame 45   # draws only frame 45 (PNG)

The final files are results_m3/runs/<clip>/<run>/video_sensitivity_finetuned.b11.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

import b11_bitstream
from m2_codec import FPS, H, W, decode_weights, frame_times, render, save_png
from overfit_test import find_ffmpeg, pick_device


def load(path, device):
    data = Path(path).read_bytes()
    if len(data) > 4 and data[4] == b11_bitstream.VERSION:
        return b11_bitstream.decode(data, device)
    return decode_weights(data, device)                      # version 1 file from M2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--out", help="output video (default: same name with .mp4)")
    ap.add_argument("--loops", type=int, default=3, help="repeat the clip this many times (default 3)")
    ap.add_argument("--frame", type=int, help="draw only this frame and save it as PNG")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--play", action="store_true", help="open the result")
    args = ap.parse_args()

    src, device = Path(args.file), pick_device(args.device)
    t0 = time.perf_counter()
    model, n = load(src, device)
    params = sum(p.numel() for p in model.parameters())
    size = src.stat().st_size
    print(f"File    : {src.name}, {size / 1024:.1f} KB = {size * 8 / (n / FPS) / 1000:.0f} kbps for {n / FPS:.1f} s")
    print(f"Network : {params:,} weights, rebuilt in {time.perf_counter() - t0:.2f} s on {device.type}")
    with torch.no_grad():
        model(frame_times(n)[:1].to(device))                 # warm-up

    if args.frame is not None:
        if not 0 <= args.frame < n:
            raise SystemExit(f"--frame must be between 0 and {n - 1}")
        t0 = time.perf_counter()
        with torch.no_grad():
            img = (model(frame_times(n)[args.frame:args.frame + 1].to(device))[0].clamp(0, 1) * 255)
            img = img.round().byte().permute(1, 2, 0).cpu().numpy()
        dst = src.with_name(f"{src.stem}_frame{args.frame:03d}.png")
        save_png(img, dst)
        print(f"Frame {args.frame} drawn directly in {(time.perf_counter() - t0) * 1000:.0f} ms -> {dst}")
    else:
        t0 = time.perf_counter()
        frames = render(model, n, device)
        s = time.perf_counter() - t0
        print(f"Decoded : {n} frames in {s:.2f} s = {n / s:.0f} frames per second ({n / s / FPS:.1f}x real time)")
        dst = Path(args.out) if args.out else src.with_suffix(".mp4")
        subprocess.run([find_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "12",
                        "-pix_fmt", "yuv420p", str(dst)], input=frames.tobytes() * max(1, args.loops), check=True)
        print(f"Video   : {dst}  (an ordinary .mp4 copy, only for watching)")
    if args.play:
        if sys.platform == "win32":
            os.startfile(dst.resolve())
        else:
            subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(dst)])


if __name__ == "__main__":
    main()
