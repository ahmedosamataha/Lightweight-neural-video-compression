#!/usr/bin/env python3
"""
B11 - add more x264 quality levels to the existing baseline, without the original
UVG files. It encodes data/<clip>/reference.yuv (made by prepare_uvg_x264.py) at the
CRF values that are not in data/results/x264_results.csv yet, measures them exactly as
before (same function, same preset), adds the rows to the CSV and redraws the RD plots.
Rows already in the CSV are kept as they are.

Example (adds lower bitrates, CRF 46, 49 and 51, for both clips):
  python extend_x264.py --clips HoneyBee Jockey --crf 46 49 51
"""
import argparse
import csv
import subprocess
from pathlib import Path
from types import SimpleNamespace

from prepare_uvg_x264 import encode_x264, find_ffmpeg, plot

COLS = ["clip", "frames", "width", "height", "fps", "crf", "bytes", "kbps", "bpp",
        "psnr_y", "psnr_yuv", "encode_s", "decode_s", "decode_fps"]


def as_numbers(row):
    out = {}
    for k, v in row.items():
        if k == "clip":
            out[k] = v
        elif k in ("frames", "width", "height", "fps", "crf", "bytes"):
            out[k] = int(float(v))
        else:
            out[k] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", default=["HoneyBee", "Jockey"])
    ap.add_argument("--crf", type=int, nargs="+", default=[46, 49, 51])
    ap.add_argument("--data", default="data")
    ap.add_argument("--preset", default="medium", help="must match the original run (default medium)")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    data = Path(args.data)
    csv_path = data / "results" / "x264_results.csv"
    if not csv_path.exists():
        raise SystemExit(f"{csv_path} not found. Copy the data folder from the M1 run first.")
    with open(csv_path) as f:
        rows = [as_numbers(r) for r in csv.DictReader(f)]

    ff = find_ffmpeg()
    for clip in args.clips:
        old = [r for r in rows if r["clip"] == clip]
        if not old:
            print(f"[{clip}] no existing rows in the CSV, skipping.")
            continue
        ref = data / clip / "reference.yuv"
        if not ref.exists():
            print(f"[{clip}] {ref} not found, skipping.")
            continue
        w, h, fps = old[0]["width"], old[0]["height"], old[0]["fps"]
        n = ref.stat().st_size // (w * h * 3 // 2)
        a = SimpleNamespace(width=w, height=h, fps_out=fps, preset=args.preset, threads=args.threads)
        done = {r["crf"] for r in old}
        for crf in args.crf:
            if crf in done:
                print(f"[{clip}] crf {crf} already measured, keeping the existing row.")
                continue
            r = encode_x264(ff, ref, data / clip, crf, n, a)
            r.update(clip=clip, frames=n, width=w, height=h, fps=fps)
            rows.append(r)
            print(f"[{clip}] crf {crf:>2}: {r['kbps']:>9.1f} kbps  Y-PSNR {r['psnr_y']:.2f} dB  "
                  f"YUV-PSNR {r['psnr_yuv']:.2f} dB")
        plot([r for r in rows if r["clip"] == clip], data / "results" / f"rd_{clip}.png", clip)

    rows.sort(key=lambda r: (r["clip"], r["crf"]))
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLS)
        wr.writeheader()
        wr.writerows({k: r[k] for k in COLS} for r in rows)
    version = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    with open(data / "results" / "settings.txt", "a") as f:
        f.write(f"extended with extend_x264.py: crf={args.crf} preset={args.preset} ({version})\n")
    print(f"\nUpdated {csv_path}")


if __name__ == "__main__":
    main()
