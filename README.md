# B11: Lightweight Neural Video Compression for a Single Clip

CSE 681 Digital Image Processing & Video Processing, team project (Fall 2026).

Team: Ahmed Osama Mohamed Taha (2400044), Mohamed Alharouni (2400497),
Aly Ihab Ahmed Ahmed (2400021).

We compress a short video by training a small neural network to reproduce it, then
store the network's weights (rounded to 8 or 6 bits) as the compressed file. The
network takes a frame number and outputs the whole frame (a NeRV-style model). We
compare this against x264 (H.264) on two UVG clips, HoneyBee and Jockey, using the
same reference video and the same PSNR measurement for both.

## Setup

Python 3.10 or newer, and ffmpeg with libx264 on the PATH (or `pip install imageio-ffmpeg`).

```
pip install -r requirements.txt
```

On a machine with an NVIDIA GPU, install the CUDA build of PyTorch instead of the
default one, otherwise training runs on the CPU and is very slow:

```
pip uninstall -y torch
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

## Data

The UVG sequences (https://ultravideo.fi, CC BY-NC 3.0) are not in this repository
because of their size. Download the 1920x1080, 8-bit, YUV RAW versions of HoneyBee
and Jockey, extract the `.7z` files into a folder (for example `raw/`), and keep the
original file names.

## How to run

All commands are run from the repository root.

1. Prepare the clips and measure the x264 baseline (M1). This cuts the first 3 s,
   converts to 30 fps and 960x540, and encodes at CRF 18 to 43:

   ```
   python prepare_uvg_x264.py raw/HoneyBee_1920x1080_120fps_420_8bit_YUV.yuv raw/Jockey_1920x1080_120fps_420_8bit_YUV.yuv
   ```

   Output: `data/<clip>/reference.yuv`, `data/<clip>/x264_crf*.264`,
   `data/results/x264_results.csv` and one RD plot per clip.

2. Feasibility test (M1, optional):

   ```
   python m1_feasibility.py data/HoneyBee/reference.yuv --report-dir b11_m1
   ```

3. Neural codec and comparison with x264 (M2). First a 2 to 3 minute check, then the
   real runs, one clip at a time:

   ```
   python m2_codec.py --quick
   python m2_codec.py --clips HoneyBee
   python m2_codec.py --clips Jockey
   ```

   Each clip trains 4 network sizes (about 25k, 50k, 100k and 200k parameters) for
   600 epochs. Finished runs are skipped if the script is started again, so it can be
   stopped and resumed. `python m2_codec.py --plots-only` redraws the charts.

## What m2_codec.py does

For each clip and network size:

1. Trains the network on all 90 frames (MSE loss, Adam, learning rate 2e-3 with a
   short warm-up and cosine decay, 2 frames per step, seed 0).
2. Rounds every weight to 8 bits (and 6 bits) with one minimum and step size per
   tensor, packs the values tightly and compresses the result with LZMA. This file
   (`results/runs/<clip>/<run>/video_8bit.b11`) is the compressed video, and its size
   gives the bitrate.
3. Decodes the file with a fresh network, draws all frames, converts them to YUV
   4:2:0 with ffmpeg, and computes PSNR against `reference.yuv` with the same function
   used for x264 (`psnr` in `prepare_uvg_x264.py`, 6:1:1 YUV weighting).
4. Records encode time (training plus compression) and decode time (reading the file
   plus drawing all frames on the same device the model was trained on).

## Outputs

| File | Contents |
|---|---|
| `results/m2_results.csv` | One row per clip, size and bit depth |
| `results/rd_vs_x264_<clip>.png` | Rate-distortion curves, ours and x264 |
| `results/frames_<clip>.png` | Frame 45: original, x264 and ours at a similar bitrate |
| `results/training_curves_<clip>.png` | Training PSNR per epoch |
| `results/m2_summary.json` | All results, settings and software versions |
| `results/requirements_used.txt` | Exact package versions of the run |

## Notes

- There is no train/test split: the network is meant to memorize the clip it is
  evaluated on, as in other per-video neural codecs (NeRV, C3).
- PSNR printed during training is in RGB and only tracks progress. All reported
  results use the YUV-PSNR computed by ffmpeg.
- The seed is fixed, but cuDNN may pick different kernels between runs, so results
  can differ very slightly on a GPU.
