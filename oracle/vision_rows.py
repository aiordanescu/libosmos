"""the image source's rows directory from the oracle's dumps (osmos-serve's --vision-rows; tools/serve/images.c's
format): each case's img<k>.f32 (mtmd's rows for its image) as <hash>.rows - "OSRW", version 1, t, h, w, rows, embd
(u32 each), then the F32 rows - the hash its PNG's bytes' 64-bit FNV-1a (osmos-api's). --other <png> <png>: the second
PNG's rows (an image of the same grid) written under the first's hash in reverse row order - an image that is not it,
for tools/serve/vision_test.py's prefix miss.

    python3 oracle/vision_rows.py <oracle model dir> <cases dir> <out dir> [--other <png> <png>]"""
import os
import struct
import sys

MAGIC, VERSION = 0x5752534F, 1


def fnv(b):
    h = 1469598103934665603
    for x in b:
        h = ((h ^ x) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def write(out, h, grid, rows):
    t, gh, gw = grid
    n = t * gh * gw
    embd = len(rows) // 4 // n
    assert embd * n * 4 == len(rows)
    with open(os.path.join(out, "%016x.rows" % h), "wb") as f:
        f.write(struct.pack("<7I", MAGIC, VERSION, t, gh, gw, n, embd) + rows)
    return embd


def main():
    dumps, cases, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    seen = {}
    for name in sorted(os.listdir(dumps)):
        d = os.path.join(dumps, name)
        if not os.path.exists(os.path.join(d, "images.txt")):
            continue
        pngs = [l.split()[1] for l in open(os.path.join(cases, name + ".case")) if l.startswith("image ")]
        for k, line in enumerate(open(os.path.join(d, "images.txt"))):
            _, _, t, gh, gw = (int(x) for x in line.split())
            png = os.path.join(cases, os.path.basename(pngs[k]))
            rows = open(os.path.join(d, "img%d.f32" % k), "rb").read()
            h = fnv(open(png, "rb").read())
            embd = write(out, h, (t, gh, gw), rows)
            seen[os.path.basename(png)] = ((t, gh, gw), rows, embd)
            print("%s %016x %dx%dx%d %d" % (os.path.basename(png), h, t, gh, gw, embd))
    if "--other" in sys.argv:
        other, like = sys.argv[sys.argv.index("--other") + 1:sys.argv.index("--other") + 3]
        grid, rows, embd = seen[os.path.basename(like)]
        n = len(rows) // (4 * embd)
        rev = b"".join(rows[(n - 1 - r) * 4 * embd:(n - r) * 4 * embd] for r in range(n))
        h = fnv(open(other, "rb").read())
        write(out, h, grid, rev)
        print("%s %016x (the other: %s's rows reversed)" % (os.path.basename(other), h, os.path.basename(like)))


if __name__ == "__main__":
    main()
