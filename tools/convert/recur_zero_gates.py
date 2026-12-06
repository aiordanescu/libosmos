"""recur_zero_gates.py - a copy of a gated (alesha-v3) or depth-attention (Loop4-HC) loop adapter with every bridge
gate zero: each bridge then the references' short circuit (the entry the anchor itself, a mixer nothing), so the
looped forward at any T computes what T = 1 does - pass p's core layers see pass 0's inputs again, each in its own
state slot. tests/gpu/test_recur_q4x_golden.hip holds such a copy to the stock bits ("gate 0"): the schedule, the
slots, the rings, rollback and identity plumbing, without any bridge's arithmetic. LoRAs are kept (an all-zero LoRA
is skipped either way; Titus's are all zero).

    python3 tools/convert/recur_zero_gates.py <ckpt.safetensors> <out dir>

writes <out dir>/<ckpt>.safetensors and its sidecar <ckpt>.json (copied as is). a gate is a tensor whose last name part
starts with g_ (g_state_*, g_mix_*, g_open_*), gamma or delta_kappa / dkappa_. no dependencies: the safetensors header
read and written as JSON, every other tensor's bytes copied.
"""
import json
import os
import shutil
import struct
import sys

GATES = ("g_", "gamma", "delta_kappa", "dkappa_")


def is_gate(name):
    return name.rsplit(".", 1)[-1].startswith(GATES)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = sys.argv[1], sys.argv[2]
    stem = os.path.basename(src)[: -len(".safetensors")]
    os.makedirs(out, exist_ok=True)
    with open(src, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        head = f.read(n)
        meta = json.loads(head)
        data = f.read()
    body = bytearray(data)
    zeroed = 0
    for name, t in meta.items():
        if name == "__metadata__" or not is_gate(name):
            continue
        a, b = t["data_offsets"]
        body[a:b] = bytes(b - a)
        zeroed += 1
    if not zeroed:
        sys.exit(f"{src}: no gate tensors found")
    with open(os.path.join(out, stem + ".safetensors"), "wb") as f:
        f.write(struct.pack("<Q", n))
        f.write(head)
        f.write(body)
    shutil.copyfile(src[: -len(".safetensors")] + ".json", os.path.join(out, stem + ".json"))
    print(f"{stem}: {zeroed} gate tensors zeroed of {len(meta) - ('__metadata__' in meta)}")


if __name__ == "__main__":
    main()
