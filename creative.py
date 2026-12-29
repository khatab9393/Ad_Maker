"""Everything visual: cut the product out of its photo, make backdrops, lay out posters."""
import colorsys
import gc
import os
import sys

# The installed torchvision does not match the installed torch, and importing it crashes.
# Nothing here needs it, so hide it from diffusers/transformers.
sys.modules.setdefault("torchvision", None)

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

IMAGE_MODEL = os.getenv("IMAGE_MODEL", "stabilityai/sd-turbo")
W, H = 1080, 1350  # 4:5, the tallest format most feeds show


# ---------------------------------------------------------------- cutout
def _flood_backdrop(im):
    h, w = im.shape[:2]
    g = cv2.bilateralFilter(im, 7, 12, 5)
    ff = np.zeros((h + 2, w + 2), np.uint8)
    seeds = [(1, 1), (w - 2, 1), (1, h - 2), (w - 2, h - 2), (w // 2, 1), (w // 2, h - 2), (1, h // 2), (w - 2, h // 2)]
    for s in seeds:
        cv2.floodFill(g.copy(), ff, s, 0, (1,) * 3, (1,) * 3, 4 | cv2.FLOODFILL_MASK_ONLY | (1 << 8))
    return ff[1:-1, 1:-1]


def _backdrop_model(im, bg):
    """Fit a smooth surface to the backdrop, so uneven studio lighting is not mistaken for product."""
    h, w = im.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    x, y = xx / w * 2 - 1, yy / h * 2 - 1
    f = np.stack([x**i * y**j for i in range(6) for j in range(6 - i)], -1)
    sel = np.argwhere(cv2.erode(bg, np.ones((15, 15), np.uint8)) > 0)
    if len(sel) < 500:
        return None
    sel = sel[np.random.default_rng(0).choice(len(sel), min(8000, len(sel)), False)]
    a, b = f[sel[:, 0], sel[:, 1]], im[sel[:, 0], sel[:, 1]].astype(float)
    wt = np.ones(len(a))
    for _ in range(4):
        c, *_rest = np.linalg.lstsq(a * wt[:, None], b * wt[:, None], rcond=None)
        wt = 1 / (1 + (np.abs(a @ c - b).max(1) / 3) ** 2)
    return (f @ c).astype(np.float32)


def _biggest(mask):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    return (lab == 1 + st[1:, 4].argmax()).astype(np.uint8) if n > 1 else mask


def cut_out(path):
    """Return the product as a tightly cropped RGBA image, or None if the photo has no plain backdrop."""
    rgb = np.array(Image.open(path).convert("RGB"))
    im = rgb[..., ::-1].copy()
    s = min(1, 1000 / max(im.shape[:2]))
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    bg = _flood_backdrop(im)
    if not 0.2 < bg.mean() < 0.97:
        return None
    model = _backdrop_model(im, bg)
    if model is None:
        return None
    blur = cv2.GaussianBlur(im, (5, 5), 0).astype(np.float32)
    diff = np.abs(blur - model).max(2)
    noise = np.percentile(diff[bg > 0], 90)
    fg = 1 - bg
    if noise < 5:  # even backdrop: faint edges (white on white) can be trusted
        extra = _biggest(cv2.morphologyEx((diff > max(4.5, noise * 1.3)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        extra = cv2.morphologyEx(extra, cv2.MORPH_OPEN, np.ones((13, 1), np.uint8))  # drop thin floor streaks
        ys = np.flatnonzero(fg.any(1))
        extra[int(ys[0] + 0.7 * (ys[-1] - ys[0])):] = 0  # near the floor, shading looks like product
        fg = fg | extra
    fg = _biggest(cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))

    # peel the cast shadow off the underside: darker than the backdrop but the same colour
    ratio = blur / np.maximum(model, 1)
    shadow = (ratio.max(2) - ratio.min(2) < 0.13) & (ratio.mean(2) < 1.08) & (ratio.mean(2) > 0.35)
    for x in range(w):
        ys = np.flatnonzero(fg[:, x])
        if len(ys):
            y = ys[-1]
            while y >= ys[0] and (shadow[y, x] or not fg[y, x]):
                y -= 1
            # a column that is all "shadow" is only shadow when it is a thin strip
            if y >= ys[0] or ys[-1] - ys[0] < 0.06 * h:
                fg[y + 1:, x] = 0
    ys = np.flatnonzero(fg.any(1))
    low = int(ys[-1] - 0.22 * (ys[-1] - ys[0]))  # coloured reflections on the floor are thin and flat
    fg[low:] &= cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((int(0.026 * h) | 1, 1), np.uint8))[low:]
    # near the floor, shave backdrop-coloured slivers off the outline (never deeper than the rim)
    like_bg = ((ratio.max(2) - ratio.min(2) < 0.10) & (ratio.mean(2) > 0.80)).astype(np.uint8)
    floor = int(ys[-1] - 0.13 * (ys[-1] - ys[0]))  # lowest part: also drop pale tinted reflections
    like_bg[floor:] |= ((ratio.max(2) - ratio.min(2) < 0.3) & (ratio.mean(2) > 0.72)).astype(np.uint8)[floor:]
    line = int(ys[0] + 0.6 * (ys[-1] - ys[0]))
    rim = fg - cv2.erode(fg, np.ones((3, 3), np.uint8), iterations=16)
    outside = 1 - fg
    for _ in range(16):
        outside[line:] |= (cv2.dilate(outside, np.ones((3, 3), np.uint8)) & like_bg & rim)[line:]
    fg = fg & (1 - outside)
    fg[low:] &= cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((int(0.026 * h) | 1, 1), np.uint8))[low:]
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    fg = _biggest(cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))))
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - fg)
    for i in range(1, n):
        if st[i, 4] < 0.006 * h * w:
            fg[lab == i] = 1
    if not 0.02 < fg.mean() < 0.8:
        return None
    a = cv2.GaussianBlur((fg * 255).astype(np.uint8), (7, 7), 0).astype(float)
    a = np.clip((a - 150) * 2.4, 0, 255).astype(np.uint8)
    out = Image.fromarray(np.dstack([im[..., ::-1], a]))
    return out.crop(Image.fromarray(a).getbbox())


# ---------------------------------------------------------------- colours
def palette(img):
    """The product's two most characteristic colours as hex: main hue first, then the strongest contrasting hue."""
    px = np.array(img.convert("RGBA").resize((200, 200)))
    px = px[px[..., 3] > 200][:, :3]
    if len(px) < 50:
        return ["#3B5BDB", "#F08C4A"]
    hsv = cv2.cvtColor(px[None], cv2.COLOR_RGB2HSV)[0].astype(float)
    hue, sat, val = hsv[:, 0] / 180, hsv[:, 1] / 255, hsv[:, 2] / 255
    ok = (sat > 0.12) & (val > 0.25)
    if ok.sum() < 0.02 * len(px):  # black, white or grey product
        return ["#33415C", "#E0A458"]
    bins = (hue * 24).astype(int) % 24

    def pick(allowed):
        weight = np.bincount(bins[allowed], weights=(sat * val)[allowed], minlength=24)
        if weight.max() < 0.004 * len(px):
            return None, None
        b = int(weight.argmax())
        chosen = px[allowed & (bins == b)]
        s = sat[allowed & (bins == b)]
        r, g, bl = np.median(chosen[s >= np.median(s)], axis=0).astype(int)
        return "#%02X%02X%02X" % (r, g, bl), b

    first, b = pick(ok)
    gap = np.minimum((bins - b) % 24, (b - bins) % 24)
    second, _ = pick(ok & (gap > 3))
    if second is None:  # one-colour product: pair it with a neighbour hue
        h_, l_, s_ = colorsys.rgb_to_hls(*(v / 255 for v in _rgb(first)))
        second = "#%02X%02X%02X" % tuple(int(v * 255) for v in colorsys.hls_to_rgb((h_ + 0.45) % 1, 0.6, min(s_, 0.5)))
    return [first, second]


def _rgb(hx):
    return tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))


def _tone(hx, light, sat=None):
    h, _, s = colorsys.rgb_to_hls(*(v / 255 for v in _rgb(hx)))
    return tuple(int(v * 255) for v in colorsys.hls_to_rgb(h, light, s if sat is None else min(s, sat)))


# ---------------------------------------------------------------- backdrops
class Backdrops:
    """Loads the image model once and paints empty scenes for the product to stand in."""

    def __init__(self):
        import torch

        if not hasattr(torch.jit, "script"):  # removed in new torch, still used as a decorator by diffusers
            torch.jit.script = lambda fn=None, *a, **k: fn if fn is not None else (lambda g: g)
        from diffusers import AutoPipelineForText2Image

        gpu = torch.cuda.is_available()
        self.torch = torch
        kw = {"torch_dtype": torch.float16 if gpu else torch.float32, "variant": "fp16"}
        try:
            self.pipe = AutoPipelineForText2Image.from_pretrained(IMAGE_MODEL, local_files_only=True, **kw)
        except OSError:  # not downloaded yet
            self.pipe = AutoPipelineForText2Image.from_pretrained(IMAGE_MODEL, **kw)
        if gpu:
            self.pipe.enable_model_cpu_offload()
        self.pipe.set_progress_bar_config(disable=True)

    def paint(self, scene, seed):
        prompt = f"{scene}, empty scene, clear flat ground in the foreground, soft blurred background, professional advertising photography, natural light"
        return self.pipe(
            prompt=prompt, num_inference_steps=2, guidance_scale=0.0, width=512, height=640,
            generator=self.torch.Generator("cpu").manual_seed(seed),
        ).images[0]

    def close(self):
        del self.pipe
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


# ---------------------------------------------------------------- posters
def _font(size, weight=700, width=75):
    try:
        f = ImageFont.truetype("bahnschrift.ttf", size)
        f.set_variation_by_axes([weight, width])
        return f
    except OSError:
        return ImageFont.load_default(size)


def _wrap(draw, text, font, max_w):
    lines, cur = [], ""
    for word in text.split():
        t = f"{cur} {word}".strip()
        if cur and draw.textlength(t, font=font) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = t
    return lines + [cur]


def _fit(draw, text, max_w, max_h, start):
    best = [text]
    for size in range(start, 40, -4):
        font = _font(size)
        lines = _wrap(draw, text, font, max_w)
        if len(lines) * size * 0.98 <= max_h and max(draw.textlength(l, font=font) for l in lines) <= max_w:
            break
    for w in range(int(max_w), 100, -20):  # narrowest width with the same line count: no stranded last word
        tighter = _wrap(draw, text, font, w)
        if len(tighter) > len(lines) or max(draw.textlength(l, font=font) for l in tighter) > max_w:
            break
        best = tighter
    return font, best, size


def _gradient(size, top, bottom):
    g = np.linspace(0, 1, size[1])[:, None, None]
    a = np.array(top, float) * (1 - g) + np.array(bottom, float) * g
    return Image.fromarray(np.repeat(a, size[0], 1).astype(np.uint8))


def _place(canvas, cut, width, max_h, cx, base, angle=0):
    """Stand the product on the ground line with a contact shadow and a softer spread shadow."""
    p = cut.rotate(angle, expand=True, resample=Image.BICUBIC) if angle else cut
    p = p.crop(p.getchannel("A").getbbox())
    s = min(width / p.width, max_h / p.height)
    p = p.resize((int(p.width * s), int(p.height * s)), Image.LANCZOS)
    x, y = int(cx - p.width / 2), int(base - p.height)
    for spread, squash, blur, alpha in ((1.06, 0.16, 34, 120), (0.94, 0.06, 11, 170)):
        sh = p.getchannel("A").resize((int(p.width * spread), max(8, int(p.height * squash))))
        layer = Image.new("L", canvas.size, 0)
        layer.paste(sh, (int(cx - sh.width / 2), int(base - sh.height * 0.62)))
        layer = layer.filter(ImageFilter.GaussianBlur(blur)).point(lambda v, k=alpha: v * k // 255)
        canvas.paste((12, 12, 20), (0, 0), layer)
    canvas.paste(p, (x, y), p)


def poster(ad, idx, cut, photo, scene, colors, brand=""):
    """Lay out one finished 1080x1350 ad. idx picks the layout so the four look like a series."""
    c1, c2 = colors[0], colors[1]
    headline, cta = ad["headline"], ad["cta"]

    if cut is None:  # busy photo: use it whole, under a solid colour field for the type
        canvas = Image.new("RGB", (W, H), _tone(c1 if idx % 2 else c2, 0.22, 0.6))
        ph = Image.open(photo).convert("RGB")
        s = max(W / ph.width, 860 / ph.height)
        ph = ph.resize((int(ph.width * s) + 1, int(ph.height * s) + 1), Image.LANCZOS)
        l, t = (ph.width - W) // 2, (ph.height - 860) // 2
        canvas.paste(ph.crop((l, t, l + W, t + 860)), (0, H - 860))
        ink, zone, top = (255, 255, 255), 370, 80
    else:
        bg = scene.resize((W, H), Image.LANCZOS)
        far = bg.filter(ImageFilter.GaussianBlur(9))  # shallow depth of field, also hides upscaling
        ramp = Image.fromarray(np.repeat(np.clip((np.linspace(0, 1, H)[:, None] - 0.62) * 5, 0, 1) * 255, W, 1).astype(np.uint8))
        canvas = Image.composite(bg.filter(ImageFilter.GaussianBlur(2)), far, ramp)
        # tint towards the product's colour so type and scene belong together
        dark = idx % 2 == 1
        tint = _tone(c1 if idx in (0, 1) else c2, 0.16 if dark else 0.86, 0.75)
        veil = np.clip(1 - np.linspace(0, 1, H)[:, None] / 0.62, 0, 1) ** 0.65 * (0.90 if dark else 0.95)
        canvas.paste(tint, (0, 0), Image.fromarray(np.repeat(veil * 255, W, 1).astype(np.uint8)))
        ink = (255, 255, 255) if dark else _tone(c1 if idx in (0, 1) else c2, 0.13, 0.6)
        zone, top = 400, 84
        tall = cut.height > cut.width * 1.15
        _place(canvas, cut, 640 if tall else 930, 690, W // 2, 1130, 0)

    foot = np.clip((np.linspace(0, 1, H)[:, None] - 0.8) * 5, 0, 1) * 130  # keeps the brand name readable
    canvas.paste((10, 12, 20), (0, 0), Image.fromarray(np.repeat(foot, W, 1).astype(np.uint8)))
    d = ImageDraw.Draw(canvas)
    font, lines, size = _fit(d, headline, W - 144, zone, 190)
    y = top
    for l in lines:
        d.text((72, y), l, font=font, fill=ink)
        y += int(size * 0.98)

    # foot: call to action left, brand right
    f = _font(44, 600, 85)
    tw = d.textlength(cta, font=f)
    btn = _tone(c1 if idx in (0, 1) else c2, 0.17, 0.7)
    d.rounded_rectangle((72, H - 142, 72 + tw + 72, H - 58), 14, fill=(255, 255, 255))
    d.text((108, H - 100), cta, font=f, fill=btn, anchor="lm")
    if brand:
        d.text((W - 72, H - 100), brand, font=_font(44, 600, 85), fill=(255, 255, 255), anchor="rm",
               stroke_width=0)
    return canvas
