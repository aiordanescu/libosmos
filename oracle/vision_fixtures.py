"""The vision host tests' reference values (tests/test_vision_qwen3vl.c, tests/test_vision_image.c), from transformers
and torchvision themselves: smart_resize's sizes, torchvision's bicubic antialias resize of a uint8 image (the HF
Qwen-VL processor's), the learned position table's bilinear taps and the rotary's inverse frequencies.

    python3 oracle/vision_fixtures.py      # transformers 5.27, torch 2.15, torchvision 0.29 (CPU, AVX-512)

prints C initializers; each test says which block it holds."""
import struct

import torch
from torchvision.transforms.v2 import functional as tvF
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
from transformers.vision_utils import get_vision_interpolation_indices_and_weights

FNV_SEED, FNV_PRIME = 1469598103934665603, 1099511628211


def fnv(b: bytes) -> int:
    h = FNV_SEED
    for x in b:
        h = ((h ^ x) * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def pattern(w: int, h: int) -> torch.Tensor:
    """the test image (test_vision_image.c's pattern()): RGB8, channels first"""
    img = torch.empty(3, h, w, dtype=torch.uint8)
    for y in range(h):
        for x in range(w):
            for c in range(3):
                img[c, y, x] = (x * 37 + y * 91 + c * 53 + (x * y) % 13) & 255
    return img


SIZES = [(37, 23, 32, 64), (64, 64, 32, 32), (50, 40, 100, 40), (40, 50, 40, 32), (300, 200, 96, 64), (31, 17, 31, 17)]
print("/* resize: {in_w, in_h, out_w, out_h, fnv of the RGB8 output (HWC)} */")
for iw, ih, ow, oh in SIZES:
    out = tvF.resize(pattern(iw, ih), [oh, ow], interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)
    hwc = out.permute(1, 2, 0).contiguous().numpy().tobytes()
    print(f"  {{{iw}, {ih}, {ow}, {oh}, 0x{fnv(hwc):016x}ull}},")

CASES = [(480, 640, 65536, 16777216), (17, 9000, 65536, 16777216), (50, 9000, 65536, 16777216), (1080, 1920, 65536, 16777216),
         (4000, 3000, 65536, 16777216), (5000, 5000, 65536, 16777216), (48, 80, 65536, 16777216),
         (720, 1280, 65536, 1048576), (2160, 3840, 65536, 4194304), (1, 1, 65536, 16777216), (16, 48, 0, 16777216),
         (240, 400, 65536, 16777216), (300, 302, 1024, 102400)]
print("/* smart_resize, factor 32: {height, width, min, max, h, w} (0, 0: refused) */")
for h, w, lo, hi in CASES:
    try:
        hb, wb = smart_resize(h, w, factor=32, min_pixels=lo, max_pixels=hi)
    except ValueError:
        hb, wb = 0, 0
    print(f"  {{{h}, {w}, {lo}ull, {hi}ull, {hb}, {wb}}},")

GRIDS = [(2, 2), (2, 4), (6, 10), (10, 6), (48, 48), (64, 32), (2, 96)]
print("/* position taps, side 48, merge 2: {gh, gw, fnv of the int32 indices, fnv of the F32 weights} */")
for gh, gw in GRIDS:
    idx, wt = get_vision_interpolation_indices_and_weights(torch.tensor([[1, gh, gw]]), 48, mode="bilinear",
                                                           align_corners=True, spatial_merge_size=2)
    ib = idx.to(torch.int32).numpy().tobytes()
    wb = wt.to(torch.float32).numpy().tobytes()
    print(f"  {{{gh}, {gw}, 0x{fnv(ib):016x}ull, 0x{fnv(wb):016x}ull}},")

spatial = 72 // 2
inv = 1.0 / (10000.0 ** (torch.arange(0, spatial, 2, dtype=torch.float) / spatial))
print("/* the rotary's inverse frequencies, head_dim 72, theta 10000 (F32 bits) */")
print("  " + ", ".join(f"0x{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08x}u" for v in inv))
pos = torch.tensor([0, 1, 7, 63, 255], dtype=torch.float)
freqs = pos[:, None] * inv
print("/* cos and sin at positions 0, 1, 7, 63, 255 for j 0, 5, 17: {p, j, cos bits, sin bits} */")
for pi, p in enumerate([0, 1, 7, 63, 255]):
    for j in (0, 5, 17):
        c = struct.unpack('<I', struct.pack('<f', float(freqs[pi, j].cos())))[0]
        s = struct.unpack('<I', struct.pack('<f', float(freqs[pi, j].sin())))[0]
        print(f"  {{{p}, {j}, 0x{c:08x}u, 0x{s:08x}u}},")
