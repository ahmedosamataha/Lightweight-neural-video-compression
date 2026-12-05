#!/usr/bin/env python3
"""
B11 - Milestone 1 helper: prepare UVG clips and measure the x264 baseline.

What it does, for every UVG .yuv file you give it:
  1. PREPARE  - cut a short piece (default 3 s), lower the frame rate
                (default 30 fps) and shrink it (default 960x540).
                Saves a raw "reference" clip (.yuv) and, optionally, PNG frames
                for training the neural network.
  2. ENCODE   - compress the reference with x264 at several quality levels (CRF).
  3. MEASURE  - file size -> bitrate (kbps) and bits-per-pixel,
                quality -> PSNR (Y channel and YUV-weighted 6:1:1),
                plus encode and decode time.
  4. REPORT   - writes results/x264_results.csv and an RD plot per clip.

Before running:
  * Download clips from https://ultravideo.fi/#testsequences
    (choose 1920x1080, 8-bit, YUV/RAW) and extract the .7z with 7-Zip.
  * Install ffmpeg with libx264 (or: pip install imageio-ffmpeg).

Example:
  python prepare_uvg_x264.py raw/HoneyBee_1920x1080_120fps_420_8bit_YUV.yuv \
                             raw/Jockey_1920x1080_120fps_420_8bit_YUV.yuv
"""
import argparse
import csv
import re
import shutil
import subprocess
import time
from pathlib import Path

DEFAULT_CRFS = [18, 23, 28, 33, 38, 43]   # low CRF = high quality / big file


# ---------------------------------------------------------------- helpers ---
def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg not found. Install it, or run: pip install imageio-ffmpeg")


def run(cmd):
    """Run a command; return (stderr text, seconds taken). Stop on error."""
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError("Command failed:\n" + " ".join(map(str, cmd)) + "\n" + p.stderr[-2000:])
    return p.stderr, dt


def parse_uvg_name(path):
    """Read width, height and fps from a UVG file name like Beauty_1920x1080_120fps_..."""
    name = Path(path).name
    size = re.search(r"(\d+)x(\d+)", name)
    fps = re.search(r"(\d+)fps", name)
    return (int(size.group(1)), int(size.group(2))) if size else None, int(fps.group(1)) if fps else None


def raw_input_args(width, height, fps):
    return ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}", "-r", str(fps)]


# ---------------------------------------------------------------- steps -----
def prepare_clip(ff, src, out_dir, src_size, src_fps, args):
    """Cut, lower frame rate and resize. Returns path of the reference .yuv and frame count."""
    n_frames = int(round(args.seconds * args.fps_out))
    ref = out_dir / "reference.yuv"
    vf = f"fps={args.fps_out},scale={args.width}:{args.height}:flags=lanczos"
    run([ff, "-y", "-hide_banner", *raw_input_args(*src_size, src_fps), "-i", str(src),
         "-ss", str(args.start), "-vf", vf, "-frames:v", str(n_frames),
         "-pix_fmt", "yuv420p", "-f", "rawvideo", str(ref)])

    # count the frames actually written (clip may be shorter than requested)
    frame_bytes = args.width * args.height * 3 // 2
    n_written = ref.stat().st_size // frame_bytes
    if n_written == 0:
        raise RuntimeError(f"No frames written for {src}. Check --start / --seconds.")

    if args.png:
        png_dir = out_dir / "frames_png"
        png_dir.mkdir(exist_ok=True)
        run([ff, "-y", "-hide_banner", *raw_input_args(args.width, args.height, args.fps_out),
             "-i", str(ref), str(png_dir / "frame_%04d.png")])
    return ref, n_written


def psnr(ff, decoded_cmd_input, ref, args):
    """Compare a decoded video with the reference using ffmpeg's psnr filter."""
    err, _ = run([ff, "-hide_banner", *decoded_cmd_input,
                  *raw_input_args(args.width, args.height, args.fps_out), "-i", str(ref),
                  "-lavfi", "[0:v][1:v]psnr", "-f", "null", "-"])
    m = re.search(r"PSNR y:([\d.inf]+) u:([\d.inf]+) v:([\d.inf]+) average:([\d.inf]+)", err)
    if not m:
        raise RuntimeError("Could not read PSNR from ffmpeg output:\n" + err[-1000:])
    y, u, v, _ = (float(x) for x in m.groups())
    return y, (6 * y + u + v) / 8          # Y-PSNR and the common 6:1:1 weighted YUV-PSNR


def encode_x264(ff, ref, out_dir, crf, n_frames, args):
    stream = out_dir / f"x264_crf{crf}.264"          # raw H.264 stream: no container overhead
    _, enc_s = run([ff, "-y", "-hide_banner", *raw_input_args(args.width, args.height, args.fps_out),
                    "-i", str(ref), "-c:v", "libx264", "-preset", args.preset, "-crf", str(crf),
                    "-pix_fmt", "yuv420p", "-threads", str(args.threads), "-f", "h264", str(stream)])
    _, dec_s = run([ff, "-hide_banner", "-i", str(stream), "-f", "null", "-"])

    bits = stream.stat().st_size * 8
    duration = n_frames / args.fps_out
    psnr_y, psnr_yuv = psnr(ff, ["-r", str(args.fps_out), "-i", str(stream)], ref, args)
    return {
        "crf": crf,
        "bytes": stream.stat().st_size,
        "kbps": round(bits / duration / 1000, 2),
        "bpp": round(bits / (args.width * args.height * n_frames), 5),
        "psnr_y": round(psnr_y, 3),
        "psnr_yuv": round(psnr_yuv, 3),
        "encode_s": round(enc_s, 3),
        "decode_s": round(dec_s, 3),
        "decode_fps": round(n_frames / dec_s, 1),
    }


def plot(rows, out_png, clip):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed, skipping plot)")
        return
    rows = sorted(rows, key=lambda r: r["kbps"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["kbps"] for r in rows], [r["psnr_yuv"] for r in rows], "o-", label="x264")
    for r in rows:
        ax.annotate(f"crf {r['crf']}", (r["kbps"], r["psnr_yuv"]), fontsize=7,
                    textcoords="offset points", xytext=(4, -10))
    ax.set_xlabel("Bitrate (kbps)")
    ax.set_ylabel("YUV-PSNR 6:1:1 (dB)")
    ax.set_title(f"Rate–distortion: {clip}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main ------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="UVG .yuv files (extracted from the .7z downloads)")
    ap.add_argument("--out", default="data", help="output folder (default: data)")
    ap.add_argument("--start", type=float, default=0, help="start time in seconds (default 0)")
    ap.add_argument("--seconds", type=float, default=3, help="clip length in seconds (default 3)")
    ap.add_argument("--fps-out", type=int, default=30, help="output frame rate (default 30)")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--src-size", help="source size WxH if not in the file name, e.g. 1920x1080")
    ap.add_argument("--src-fps", type=int, help="source fps if not in the file name, e.g. 120")
    ap.add_argument("--crf", type=int, nargs="+", default=DEFAULT_CRFS, help="x264 CRF values")
    ap.add_argument("--preset", default="medium", help="x264 preset (default medium)")
    ap.add_argument("--threads", type=int, default=0, help="x264 threads, 0 = auto")
    ap.add_argument("--png", action="store_true", help="also save PNG frames for training")
    args = ap.parse_args()

    if args.width % 2 or args.height % 2:
        raise SystemExit("--width and --height must be even numbers (needed for YUV 4:2:0).")

    ff = find_ffmpeg()
    version = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    out_root = Path(args.out)
    results_dir = out_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using {version}")

    all_rows = []
    for src in args.inputs:
        src = Path(src)
        size, fps = parse_uvg_name(src)
        if args.src_size:
            size = tuple(int(v) for v in args.src_size.lower().split("x"))
        if args.src_fps:
            fps = args.src_fps
        if not size or not fps:
            raise SystemExit(f"Can't tell size/fps of {src.name}; pass --src-size and --src-fps.")

        clip = src.name.split("_")[0]
        clip_dir = out_root / clip
        clip_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[{clip}] preparing {args.seconds}s @ {args.fps_out} fps, {args.width}x{args.height} ...")
        ref, n = prepare_clip(ff, src, clip_dir, size, fps, args)
        print(f"[{clip}] {n} frames ready -> {ref}")

        rows = []
        for crf in args.crf:
            r = encode_x264(ff, ref, clip_dir, crf, n, args)
            r.update(clip=clip, frames=n, width=args.width, height=args.height, fps=args.fps_out)
            rows.append(r)
            print(f"[{clip}] crf {crf:>2}: {r['kbps']:>9.1f} kbps  {r['bpp']:.4f} bpp  "
                  f"Y-PSNR {r['psnr_y']:.2f} dB  YUV-PSNR {r['psnr_yuv']:.2f} dB")
        plot(rows, results_dir / f"rd_{clip}.png", clip)
        all_rows += rows

    cols = ["clip", "frames", "width", "height", "fps", "crf", "bytes", "kbps", "bpp",
            "psnr_y", "psnr_yuv", "encode_s", "decode_s", "decode_fps"]
    csv_path = results_dir / "x264_results.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(all_rows)
    (results_dir / "settings.txt").write_text(
        f"{version}\npreset={args.preset}\ncrf={args.crf}\nstart={args.start}s seconds={args.seconds}\n"
        f"fps_out={args.fps_out} size={args.width}x{args.height}\n")
    print(f"\nDone. Results: {csv_path}")


if __name__ == "__main__":
    main()
