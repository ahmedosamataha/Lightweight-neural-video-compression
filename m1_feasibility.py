#!/usr/bin/env python3
"""
B11 - Milestone 1: finish the "Feasibility & Compute Plan" section automatically.

It does three things:
  1. Detects your hardware (CPU, RAM, GPU and its memory).
  2. Runs two tests with the TinyNeRV network from overfit_test.py:
       a) PROOF OF CONCEPT: memorize the first 10 frames of the clip (300 epochs)
          -> PSNR and an original-vs-network comparison image;
       b) TIMING: train on the full 90-frame clip for a few epochs
          -> seconds per epoch, used to estimate a full 300-epoch run.
  3. Writes the results into the report:
       <report-dir>/feasibility_results.tex   (included by report.tex)
       <report-dir>/figures/poc_<clip>.png
       results/feasibility.json               (raw numbers, for your records)

Put this file next to overfit_test.py, then run (Windows example):
  python m1_feasibility.py data\\HoneyBee\\reference.yuv --report-dir b11_m1 --machine "Dell Precision 5570 laptop"

Afterwards, upload feasibility_results.tex and figures/poc_<clip>.png to your
Overleaf project (or re-upload the whole report folder) and recompile.
"""
import argparse
import json
import platform
import re
import shutil
import subprocess
from pathlib import Path

import torch

from overfit_test import load_frames, pick_device, train_and_eval

PLANNED_FULL_EPOCHS = 300   # epochs for one full training run
PLANNED_RUNS = 10           # 2 clips x 5 model sizes (bit depth is applied after training)


# ---------------------------------------------------------------- hardware --
def cpu_name():
    try:
        if platform.system() == "Windows":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown CPU"


def ram_gb():
    try:
        if platform.system() == "Windows":
            import ctypes

            class MEMSTATUS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            s = MEMSTATUS()
            s.dwLength = ctypes.sizeof(MEMSTATUS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return round(s.ullTotalPhys / 1024 ** 3)
        if platform.system() == "Darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
            return round(int(out) / 1024 ** 3)
        kb = int(re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1))
        return round(kb / 1024 ** 2)
    except Exception:
        return None


def nvidia_smi_gpu():
    """GPU name from nvidia-smi, even if PyTorch can't use it."""
    if not shutil.which("nvidia-smi"):
        return None
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    if not out:
        return None
    name, mem = [x.strip() for x in out.splitlines()[0].split(",")]
    return name, round(int(mem) / 1024)


def gpu_info():
    """Returns (description, usable_by_pytorch)."""
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return f"{p.name}, {round(p.total_memory / 1024 ** 3)} GB", True
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "Apple Silicon GPU (MPS)", True
    smi = nvidia_smi_gpu()
    if smi:
        return f"{smi[0]}, {smi[1]} GB", False
    return None, False


def clean(text):
    """Tidy hardware names and make them safe for LaTeX."""
    text = re.sub(r"\((R|TM|tm|r)\)|[®™]", "", text)
    text = re.sub(r"\s*(CPU\s*)?@.*$", "", text)       # drop "CPU @ 2.40GHz"
    text = re.sub(r"\s{2,}", " ", text).strip()
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}")]:
        text = text.replace(a, b)
    return text


def os_name():
    if platform.system() == "Windows":
        build = int(platform.version().split(".")[-1]) if platform.version() else 0
        return "Windows 11" if build >= 22000 else f"Windows {platform.release()}"
    if platform.system() == "Darwin":
        return f"macOS {platform.mac_ver()[0]}"
    return "Linux"


def fmt_minutes(seconds):
    m = seconds / 60
    return f"{m:.0f} minutes" if m >= 10 else f"{m:.1f} minutes"


# ---------------------------------------------------------------- report ----
def write_tex(path, hw, poc, timing, clip, full_run_s, sweep_h, image_rel):
    machine = f" is a {hw['machine']}" if hw["machine"] else ""
    gpu_part = f"GPU: {hw['gpu']}" if hw["gpu"] else "no dedicated GPU"
    device = "GPU" if timing["device"].startswith(("cuda", "mps")) else "CPU only"

    if sweep_h <= 24:
        verdict = "which fits comfortably within the project window"
    elif sweep_h <= 72:
        verdict = ("which is feasible within the project window if runs are scheduled overnight; "
                   "free Google Colab GPUs can shorten it further")
    else:
        verdict = ("which is too slow on this machine alone; we will reduce the number of epochs, "
                   "use smaller test resolutions for development, and run the final sweep on free "
                   "Google Colab GPUs")

    tex = rf"""% ------------------------------------------------------------
% Generated by m1_feasibility.py -- re-run the script to update.
% ------------------------------------------------------------
Our machine{machine} (CPU: {hw['cpu']}; RAM: {hw['ram']}\,GB; {gpu_part};
{hw['os']}). All tests below ran on the {device}.

We ran two feasibility tests with a first version of the network
(\texttt{{overfit\_test.py}}, {poc['params']:,} parameters), summarized in
Table~\ref{{tab:feas}}. The \emph{{proof-of-concept}} test trained the network on the
first {poc['frames']} frames of {clip} for {poc['epochs']} epochs; the \emph{{timing}} test
trained on all {timing['frames']} frames of the clip for {timing['epochs']} epochs to measure the
cost of one epoch at full clip length.

\begin{{table}}[h]
\centering
\caption{{Feasibility tests on {clip} (960$\times$540). PSNR is measured in RGB for this
quick check only; final comparisons will use the same YUV-PSNR routine as x264.}}
\label{{tab:feas}}
\begin{{tabular}}{{@{{}}lrrrrr@{{}}}}
\toprule
\textbf{{Test}} & \textbf{{Frames}} & \textbf{{Epochs}} & \textbf{{s / epoch}} & \textbf{{Total time}} & \textbf{{PSNR (dB)}} \\
\midrule
Proof of concept & {poc['frames']} & {poc['epochs']} & {poc['s_per_epoch']:.2f} & {poc['train_s'] / 60:.1f} min & {poc['psnr_rgb']:.2f} \\
Timing           & {timing['frames']} & {timing['epochs']} & {timing['s_per_epoch']:.2f} & {timing['train_s'] / 60:.1f} min & -- \\
\bottomrule
\end{{tabular}}
\end{{table}}

The proof-of-concept test confirms that the training pipeline works end to end:
the untuned network reconstructs the memorized frames at {poc['psnr_rgb']:.1f}\,dB
(Figure~\ref{{fig:poc}}). Raising this quality to the level of x264 is the main
task of Milestone~2. From the timing test, one full training run
({timing['frames']} frames, {PLANNED_FULL_EPOCHS} epochs) takes about {fmt_minutes(full_run_s)}
on this machine. The planned sweep of {PLANNED_RUNS} training runs (2 clips $\times$ 5 model
sizes; the 8-bit and 6-bit versions are produced after training and need no extra runs)
therefore needs roughly {sweep_h:.1f} hours of compute, {verdict}.

\begin{{figure}}[h]
\centering
\includegraphics[width=\linewidth]{{{image_rel}}}
\caption{{Proof-of-concept result on the first frame of {clip}: original (left) and
the network's reconstruction after {poc['epochs']} epochs (right).}}
\label{{fig:poc}}
\end{{figure}}
"""
    path.write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------- main ------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("yuv", help="reference.yuv from prepare_uvg_x264.py (e.g. data/HoneyBee/reference.yuv)")
    ap.add_argument("--clip", help="clip name for the report (default: taken from the folder name)")
    ap.add_argument("--report-dir", default="b11_m1", help="folder containing report.tex")
    ap.add_argument("--machine", default="", help='e.g. "Dell Precision 5570 laptop"')
    ap.add_argument("--poc-frames", type=int, default=10)
    ap.add_argument("--poc-epochs", type=int, default=300)
    ap.add_argument("--timing-frames", type=int, default=90)
    ap.add_argument("--timing-epochs", type=int, default=10)
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    args = ap.parse_args()

    report_dir = Path(args.report_dir)
    if not (report_dir / "report.tex").exists():
        raise SystemExit(f"report.tex not found in {report_dir}. Use --report-dir to point to it.")
    clip = args.clip or Path(args.yuv).resolve().parent.name

    # ---- 1. hardware
    gpu, gpu_usable = gpu_info()
    hw = {
        "machine": clean(args.machine) if args.machine else "",
        "cpu": clean(cpu_name()),
        "ram": ram_gb() or "?",
        "gpu": clean(gpu) if gpu else None,
        "os": clean(os_name()),
    }
    print("Hardware:", hw)
    if gpu and not gpu_usable:
        print("\n*** WARNING: an NVIDIA GPU was found, but PyTorch cannot use it. ***")
        print("Your PyTorch is the CPU-only version, so training will be much slower.")
        print("Fix (then run this script again):")
        print("  pip uninstall -y torch")
        print("  pip install torch --index-url https://download.pytorch.org/whl/cu126")
        print("Continuing on the CPU in 10 seconds (Ctrl+C to stop)...\n")
        import time
        time.sleep(10)
    dev = pick_device(args.device)

    # ---- 2. tests
    print(f"\n[1/2] Proof of concept: {args.poc_frames} frames, {args.poc_epochs} epochs")
    image = report_dir / "figures" / f"poc_{clip}.png"
    poc = train_and_eval(load_frames(args.yuv, 960, 540, args.poc_frames),
                         epochs=args.poc_epochs, device=dev, save_png=image)

    print(f"\n[2/2] Timing: {args.timing_frames} frames, {args.timing_epochs} epochs")
    timing = train_and_eval(load_frames(args.yuv, 960, 540, args.timing_frames),
                            epochs=args.timing_epochs, device=dev)

    full_run_s = timing["s_per_epoch"] * PLANNED_FULL_EPOCHS
    sweep_h = full_run_s * PLANNED_RUNS / 3600

    # ---- 3. outputs
    write_tex(report_dir / "feasibility_results.tex", hw, poc, timing, clip,
              full_run_s, sweep_h, f"figures/poc_{clip}.png")
    Path("results").mkdir(exist_ok=True)
    Path("results/feasibility.json").write_text(json.dumps(
        {"hardware": hw, "proof_of_concept": poc, "timing": timing,
         "full_run_minutes": round(full_run_s / 60, 1), "sweep_hours": round(sweep_h, 1)}, indent=2))

    print("\n================ SUMMARY ================")
    print(f"Proof of concept : {poc['frames']} frames -> {poc['psnr_rgb']:.2f} dB "
          f"in {poc['train_s'] / 60:.1f} min")
    print(f"One full run     : about {fmt_minutes(full_run_s)} ({PLANNED_FULL_EPOCHS} epochs, "
          f"{timing['frames']} frames)")
    print(f"Planned sweep    : about {sweep_h:.1f} hours for {PLANNED_RUNS} runs")
    print(f"\nWrote {report_dir / 'feasibility_results.tex'} and {image}")
    print("Upload both to Overleaf (or re-upload the report folder) and recompile.")


if __name__ == "__main__":
    main()

