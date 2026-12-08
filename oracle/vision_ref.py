"""The vision encoder's reference: transformers' own Qwen4 vision tower (Qwen4MoeVisionModel; Qwen3.8-Flash-Next's
Qwen4ExpVisionModel is the same code) with an mmproj-BF16.gguf's weights, in F32 on the CPU - the oracle for
src/vision (tests/gpu/test_vision_gpu.hip's OSMOS_TEST_VISION_REF, tools/vision's parity runs).

    python3 oracle/vision_ref.py --mmproj mmproj-BF16.gguf --image a.png [--min-pixels N] [--max-pixels N] --out P
    python3 oracle/vision_ref.py --mmproj mmproj-BF16.gguf --patches x.f32 --grid GHxGW --out P [--ref-dir D]

an image goes through transformers' processor (Qwen2VLImageProcessorFast with the file's mean and std, patch 16,
merge 2, temporal 2: torchvision's resize); patches are a frame's rows (gh gw rows of 3 x 16 x 16, the merger's
order, src/vision's layout), each repeated for the two temporal slices. writes P.rows.f32 (the merger's output),
P.embed.f32, P.block0.f32, P.blockL.f32, P.postln.f32 (the stages osmos-vision --taps writes), P.patches.f32 (a
frame's rows) and P.json (gh, gw, tokens); --all-blocks P.blocks.f32 (every block's output, in order). --ref-dir also writes ref.json, ref.patches.f32, ref.rows.f32 there.
transformers 5.27, torch 2.15 (CPU)."""
import argparse
import json
import os

import numpy as np
import torch
from gguf import GGUFReader, GGMLQuantizationType
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel


def field(r: GGUFReader, key: str):
    f = r.fields[key]
    if f.types and f.types[0].name == "ARRAY":
        return [f.parts[i].tolist()[0] for i in f.data]
    v = f.parts[f.data[0]]
    return bytes(v).decode() if f.types[0].name == "STRING" else v.tolist()[0]


def tensors(r: GGUFReader) -> dict:
    out = {}
    for t in r.tensors:
        shape = tuple(int(d) for d in reversed(t.shape.tolist()))
        if t.tensor_type == GGMLQuantizationType.BF16:
            a = (np.asarray(t.data).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif t.tensor_type == GGMLQuantizationType.F32:
            a = np.asarray(t.data).view(np.float32)
        else:
            raise SystemExit(f"{t.name}: type {t.tensor_type.name}, BF16 or F32 expected")
        out[t.name] = torch.from_numpy(a.reshape(shape).copy())
    return out


def build(path: str):
    r = GGUFReader(path)
    assert field(r, "clip.projector_type") == "qwen3vl_merger"
    e, heads = field(r, "clip.vision.embedding_length"), field(r, "clip.vision.attention.head_count")
    w = tensors(r)
    cfg = Qwen4MoeVisionConfig(depth=field(r, "clip.vision.block_count"), hidden_size=e,
                               intermediate_size=field(r, "clip.vision.feed_forward_length"), num_heads=heads,
                               out_hidden_size=field(r, "clip.vision.projection_dim"),
                               patch_size=field(r, "clip.vision.patch_size"),
                               spatial_merge_size=field(r, "clip.vision.spatial_merge_size"), temporal_patch_size=2,
                               num_position_embeddings=w["v.position_embd.weight"].shape[0],
                               hidden_act="gelu_pytorch_tanh")
    cfg._attn_implementation = "eager"
    m = Qwen4MoeVisionModel(cfg).float().eval()
    sd = {"patch_embed.proj.weight": torch.stack([w["v.patch_embd.weight"], w["v.patch_embd.weight.1"]], dim=2),
          "patch_embed.proj.bias": w["v.patch_embd.bias"], "pos_embed.weight": w["v.position_embd.weight"],
          "merger.norm.weight": w["v.post_ln.weight"], "merger.norm.bias": w["v.post_ln.bias"],
          "merger.linear_fc1.weight": w["mm.0.weight"], "merger.linear_fc1.bias": w["mm.0.bias"],
          "merger.linear_fc2.weight": w["mm.2.weight"], "merger.linear_fc2.bias": w["mm.2.bias"]}
    names = {"norm1": "ln1", "norm2": "ln2", "attn.qkv": "attn_qkv", "attn.proj": "attn_out",
             "mlp.linear_fc1": "ffn_up", "mlp.linear_fc2": "ffn_down"}
    for i in range(cfg.depth):
        for hf, g in names.items():
            for p in ("weight", "bias"):
                sd[f"blocks.{i}.{hf}.{p}"] = w[f"v.blk.{i}.{g}.{p}"]
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all("inv_freq" in k for k in missing), (missing, unexpected)
    mean = field(r, "clip.vision.image_mean")
    std = field(r, "clip.vision.image_std")
    return m, cfg, mean, std


def run(m, cfg, pixel_values: torch.Tensor, gh: int, gw: int, out: str, all_blocks: bool = False):
    stages, blocks = {}, []
    if all_blocks:
        for b in m.blocks:
            b.register_forward_hook(lambda mod, a, o: blocks.append(o.detach().clone()))
    m.blocks[0].register_forward_pre_hook(lambda mod, a: stages.__setitem__("embed", a[0].detach().clone()))
    m.blocks[0].register_forward_hook(lambda mod, a, o: stages.__setitem__("block0", o.detach().clone()))
    m.blocks[-1].register_forward_hook(lambda mod, a, o: stages.__setitem__("blockL", o.detach().clone()))
    m.merger.norm.register_forward_hook(lambda mod, a, o: stages.__setitem__("postln", o.detach().clone()))
    with torch.no_grad():
        o = m(pixel_values.float(), grid_thw=torch.tensor([[1, gh, gw]]))
    rows = o.pooler_output.float().numpy()
    rows.tofile(out + ".rows.f32")
    for k, v in stages.items():
        v.float().numpy().tofile(out + f".{k}.f32")
    if blocks:
        torch.stack(blocks).float().numpy().tofile(out + ".blocks.f32")
    frame = pixel_values.float().reshape(-1, 3, 2, cfg.patch_size, cfg.patch_size)[:, :, 0].contiguous()
    frame.numpy().tofile(out + ".patches.f32")
    meta = {"gh": gh, "gw": gw, "n_tokens": int(rows.shape[0]), "n_embd": int(rows.shape[1])}
    with open(out + ".json", "w") as f:
        json.dump(meta, f)
    return meta, frame, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--image")
    ap.add_argument("--patches")
    ap.add_argument("--grid")
    ap.add_argument("--min-pixels", type=int, default=65536)
    ap.add_argument("--max-pixels", type=int, default=16777216)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-dir")
    ap.add_argument("--all-blocks", action="store_true", help="every block's output too (P.blocks.f32)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    m, cfg, mean, std = build(a.mmproj)
    if a.image:
        from PIL import Image
        proc = Qwen2VLImageProcessor(size={"shortest_edge": a.min_pixels, "longest_edge": a.max_pixels},
                                     patch_size=cfg.patch_size, temporal_patch_size=2,
                                     merge_size=cfg.spatial_merge_size, image_mean=mean, image_std=std)
        b = proc(images=[Image.open(a.image)], return_tensors="pt")
        _, gh, gw = (int(x) for x in b["image_grid_thw"][0])
        pv = b["pixel_values"]
    else:
        gh, gw = (int(x) for x in a.grid.split("x"))
        frame = torch.from_numpy(np.fromfile(a.patches, dtype=np.float32)).reshape(gh * gw, 3, 1, cfg.patch_size,
                                                                                    cfg.patch_size)
        pv = frame.expand(-1, -1, 2, -1, -1).reshape(gh * gw, -1)
    meta, frame, rows = run(m, cfg, pv, gh, gw, a.out, a.all_blocks)
    if a.ref_dir:
        os.makedirs(a.ref_dir, exist_ok=True)
        frame.numpy().tofile(os.path.join(a.ref_dir, "ref.patches.f32"))
        rows.tofile(os.path.join(a.ref_dir, "ref.rows.f32"))
        with open(os.path.join(a.ref_dir, "ref.json"), "w") as f:
            json.dump(meta, f)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
