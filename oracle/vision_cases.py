"""the image path's oracle cases (oracle/qwen_vision_dump.cpp, DESIGN.md "image input"): three prompts and the
images they show, drawn here so any box makes the same bytes - a square, a wide and a tall picture, one or two a
prompt - a prompt of text alone (the text path's own measure against llama.cpp: the baseline) and another square
(square_other: tools/serve/vision_test.py's prefix miss, an image of the square's grid that is not it). writes
<dir>/<image>.png and <dir>/<case>.case. run: <python with Pillow> oracle/vision_cases.py <dir>"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ASK = "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def font(size):
    return ImageFont.load_default(size=size)


def square(path):  # 448 x 448: a red circle and a digit
    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    d.ellipse((64, 64, 384, 384), fill=(220, 30, 30))
    d.text((190, 150), "7", fill="white", font=font(150))
    im.save(path)


def square_other(path):  # 448 x 448 too: a blue square and another digit (the prefix's miss: same grid, not it)
    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    d.rectangle((64, 64, 384, 384), fill=(30, 60, 220))
    d.text((190, 150), "3", fill="white", font=font(150))
    im.save(path)


def wide(path):  # 640 x 320: a word on a blue band over green
    im = Image.new("RGB", (640, 320), (40, 160, 70))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 100, 640, 220), fill=(30, 60, 200))
    d.text((120, 105), "OSMOS", fill="yellow", font=font(100))
    im.save(path)


def tall(path):  # 320 x 544: three stacked squares, three colours
    im = Image.new("RGB", (320, 544), "white")
    d = ImageDraw.Draw(im)
    for i, c in enumerate([(240, 200, 0), (0, 150, 220), (130, 0, 160)]):
        d.rectangle((60, 20 + 175 * i, 260, 170 + 175 * i), fill=c)
    im.save(path)


CASES = {
    "one": (["square"], "<__media__>What shape and colour is in the picture, and which digit is on it? Answer in one sentence."),
    "wide": (["wide"], "<__media__>What word is written in this image, and in what colour? Answer briefly."),
    "text": ([], "What shape and colour is a stop sign, and what word is written on it? Answer in one sentence."),
    "two": (["tall", "square"], "First picture: <__media__>\nSecond picture: <__media__>\nHow many coloured squares are in "
                                 "the first picture, and what is in the second? Answer briefly."),
}


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name, draw in (("square", square), ("square_other", square_other), ("wide", wide), ("tall", tall)):
        draw(os.path.join(out, name + ".png"))
    for name, (imgs, text) in CASES.items():
        with open(os.path.join(out, name + ".case"), "w") as f:
            for i in imgs:
                f.write("image %s\n" % os.path.join(out, i + ".png"))
            f.write("prompt\n" + ASK % text)


if __name__ == "__main__":
    main()
