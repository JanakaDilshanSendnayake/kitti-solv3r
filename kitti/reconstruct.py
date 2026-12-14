"""3D reconstruction (point cloud + browser viewer) of a folder of frames, with fp16 on pre-Ampere GPUs (RTX 20xx).

Runs the repo's examples/streaming.py unchanged after swapping Solv3R's bf16 autocast for the precision run_kitti.py
picks (fp16 on an RTX 2070), so it neither crawls nor runs out of memory on Turing.

  python reconstruct.py --frames kitti/dataset/sequences/00/image_2 --out out/recon_s4 --config S4 --max-frames 300

Writes <out>/stream.ply (coloured points: open in MeshLab or CloudCompare), <out>/stream.html (viewer; double-click,
needs internet once for three.js) and <out>/stream.npz (poses, intrinsics, depth). All examples/streaming.py options
work (--keep, --stride, --sky-mask: the sky mask downloads a segmentation model on first use).
"""
import os
import runpy
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_kitti import set_precision  # noqa: E402

if __name__ == "__main__":
    mode = set_precision("auto", torch.device("cuda"))
    print(f"[precision] {mode}")
    sys.argv = [os.path.join(os.path.dirname(HERE), "examples", "streaming.py")] + sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
