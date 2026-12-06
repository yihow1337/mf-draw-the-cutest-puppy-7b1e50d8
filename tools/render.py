#!/usr/bin/env python3
"""Procedural renderer for the make.fun "Draw the Cutest Puppy" entry.

Draws a painterly golden puppy -- head tilted, one ear flipped inside out,
tiny knitted scarf, paws draped over the edge of a knitted blanket -- at
3072px and downscales to 1024px with LANCZOS.

Everything is built from masks: each part is rasterised as a float coverage
mask, shaded volumetrically from blurred/offset copies of itself, then coated
with thousands of tapered fur strands that sample the colour already painted
underneath so the whole coat stays harmonised.

Requires Pillow + numpy (development-time only). The committed entry.png is
the output; main.py only copies it.
"""

import math
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------- setup

SS = 3                      # supersample factor
S = 1024 * SS               # working resolution
FINAL = 1024
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

YY, XX = np.mgrid[0:S, 0:S].astype(np.float32)

LIGHT = (-0.52, -0.85)      # light direction (upper left)
ZOOM = 1.10                 # final crop-in, to fill the frame
LIMIT = 1000000             # bytes; the gate's cap is 1 MiB, keep headroom


def u(v):
    """1024-space unit -> working pixels."""
    return v * SS


def hexc(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


# ---------------------------------------------------------------- palette

BG_DEEP = hexc("#6e8f84")
BG_MID = hexc("#9ab8a7")
BG_LIGHT = hexc("#d6e4d2")
BG_GLOW = hexc("#f6e7c6")

FUR = hexc("#e5ba82")
FUR_DARK = hexc("#a9743f")
FUR_DEEP = hexc("#7d4e26")
FUR_LIGHT = hexc("#fbe6c4")
FUR_CREAM = hexc("#f1dbb4")
FUR_TIP = hexc("#fff4de")
RIM = hexc("#ffeec4")

EAR_IN = hexc("#dfab9c")
NOSE = hexc("#43272a")
NOSE_HI = hexc("#8d6a66")
BLUSH = hexc("#e58f7c")
TONGUE = hexc("#e08a8f")

EYE_TOP = hexc("#3a1e10")
EYE_BOT = hexc("#b16c22")
EYE_RING = hexc("#c98a3d")
PUPIL = hexc("#140a08")
BOUNCE = hexc("#bcd3c3")

SCARF = hexc("#c9643c")
SCARF_DK = hexc("#8e3f24")
SCARF_LT = hexc("#eda06a")

KNIT = hexc("#e9d2ac")
KNIT_DK = hexc("#bf9f74")
SHADOW = hexc("#6b4a39")


# ---------------------------------------------------------------- helpers

def mask():
    return Image.new("L", (S, S), 0)


def dr(img):
    return ImageDraw.Draw(img)


def f(m):
    return np.asarray(m, dtype=np.float32) / 255.0


def _box1d(a, r, axis):
    """Moving-average along one axis with edge padding."""
    if r < 1:
        return a
    a = np.moveaxis(a, axis, 0)
    ap = np.concatenate([np.repeat(a[:1], r, axis=0), a, np.repeat(a[-1:], r, axis=0)], axis=0)
    cs = np.cumsum(ap, axis=0, dtype=np.float32)
    zero = np.zeros_like(cs[:1])
    cs = np.concatenate([zero, cs], axis=0)
    out = (cs[2 * r + 1:] - cs[:-(2 * r + 1)]) / np.float32(2 * r + 1)
    return np.moveaxis(out, 0, axis)


def _gauss3(a, sigma):
    r = max(1, int(round((math.sqrt(4.0 * sigma * sigma + 1.0) - 1.0) / 2.0)))
    out = np.ascontiguousarray(a, dtype=np.float32)
    for _ in range(3):
        out = _box1d(out, r, 0)
        out = _box1d(out, r, 1)
    return out


def blurf(a, sigma):
    """Gaussian-ish blur in float precision.

    Wide blurs are done on a decimated copy and bilinearly re-expanded: the
    result is smooth by construction, so the lost high frequencies cost
    nothing and the big radii get cheap.
    """
    if sigma <= 0:
        return a
    a = np.ascontiguousarray(a, dtype=np.float32)
    k = 1
    while sigma / k > 5.0 and min(a.shape[0], a.shape[1]) // (k * 2) > 96:
        k *= 2
    if k == 1:
        return _gauss3(a, sigma)
    h, w = a.shape[:2]
    ph, pw = (-h) % k, (-w) % k
    ap = np.pad(a, ((0, ph), (0, pw)), mode="edge") if (ph or pw) else a
    small = ap.reshape(ap.shape[0] // k, k, ap.shape[1] // k, k).mean(axis=(1, 3))
    small = _gauss3(small, sigma / k)
    img = Image.fromarray(small, mode="F").resize((ap.shape[1], ap.shape[0]), Image.BILINEAR)
    return np.array(np.asarray(img, dtype=np.float32)[:h, :w], dtype=np.float32, copy=True)


def sstep(a, e0, e1):
    t = np.clip((a - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def epoly(cx, cy, rx, ry, rot=0.0, n=180):
    a = math.radians(rot)
    ca, sa = math.cos(a), math.sin(a)
    pts = []
    for i in range(n):
        t = 2.0 * math.pi * i / n
        x, y = rx * math.cos(t), ry * math.sin(t)
        pts.append((u(cx + x * ca - y * sa), u(cy + x * sa + y * ca)))
    return pts


def bez(p0, p1, p2, n=48):
    pts = []
    for i in range(n + 1):
        t = i / n
        mt = 1 - t
        x = mt * mt * p0[0] + 2 * mt * t * p1[0] + t * t * p2[0]
        y = mt * mt * p0[1] + 2 * mt * t * p1[1] + t * t * p2[1]
        pts.append((u(x), u(y)))
    return pts


def blob(shapes, smooth=16, soft=0.055):
    """Smooth (metaball-ish) union of ellipses / polygons."""
    m = mask()
    d = dr(m)
    for sh in shapes:
        if sh[0] == "e":
            d.polygon(epoly(*sh[1:]), fill=255)
        else:
            d.polygon([(u(x), u(y)) for x, y in sh[1]], fill=255)
    a = blurf(f(m), u(smooth))
    return sstep(a, 0.5 - soft, 0.5 + soft)


def ringf(dist, r, w):
    return np.exp(-((dist - r) / w) ** 2)


class Layer:
    """Premultiplied float RGBA canvas."""

    def __init__(self, fill=None):
        self.c = np.zeros((S, S, 3), np.float32)
        self.a = np.zeros((S, S), np.float32)
        if fill is not None:
            self.c[:] = np.asarray(fill, np.float32).reshape(1, 1, 3)
            self.a[:] = 1.0

    def put(self, m, color):
        if isinstance(color, np.ndarray) and color.ndim == 3:
            col = color
        else:
            col = np.asarray(color, np.float32).reshape(1, 1, 3)
        m3 = m[..., None]
        self.c *= (1.0 - m3)
        self.c += col * m3
        self.a *= (1.0 - m)
        self.a += m

    def mul(self, amt, color):
        col = np.asarray(color, np.float32).reshape(1, 1, 3)
        self.c *= (1.0 - amt[..., None] * (1.0 - col))

    def add(self, amt, color):
        col = np.asarray(color, np.float32).reshape(1, 1, 3)
        self.c += amt[..., None] * col * self.a[..., None]
        np.clip(self.c, 0.0, 1.0, out=self.c)

    def over(self, other):
        self.c = self.c * (1.0 - other.a[..., None]) + other.c
        self.a = self.a * (1.0 - other.a) + other.a

    def blur(self, r):
        for i in range(3):
            self.c[..., i] = blurf(self.c[..., i], u(r))
        self.a = blurf(self.a, u(r))

    def sample(self, ix, iy):
        if 0 <= ix < S and 0 <= iy < S:
            a = self.a[iy, ix]
            if a > 0.02:
                return self.c[iy, ix] / a
        return None


def volume(L, m, r=26, amt_l=0.22, amt_s=0.42, lcol=FUR_LIGHT, scol=FUR_DARK,
           dist=18.0, occ=0.0, occ_r=40.0, ocol=None):
    """Round a part out: directional light band + shadow band + edge occlusion."""
    base = blurf(m, u(r))
    dx = int(round(u(-LIGHT[0] * dist)))
    dy = int(round(u(-LIGHT[1] * dist)))
    away = np.roll(np.roll(m, dy, axis=0), dx, axis=1)
    ab = blurf(away, u(r))
    lit = np.clip(base - ab, 0.0, 1.0) * m
    shd = np.clip(ab - base, 0.0, 1.0) * m
    if amt_s:
        L.mul(shd * amt_s, scol)
    if amt_l:
        L.add(lit * amt_l, lcol)
    if occ:
        e = (1.0 - blurf(m, u(occ_r))) * m
        L.mul(e * occ, ocol if ocol is not None else scol)
    return lit, shd


def fur(L, region, count, rng, origin=None, flow=None, length=26, width=2.6,
        spread=0.22, curl=0.0, lo=0.86, hi=1.2, tint=None, alpha=0.6,
        box=None, soften=0.7, clip=True, taper=4):
    """Paint tapered strands whose colour is sampled from what is underneath."""
    lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = dr(lay)
    x0, y0, x1, y1 = box
    tint = np.zeros(3, np.float32) if tint is None else np.asarray(tint, np.float32)
    placed = 0
    tries = 0
    limit = count * 30
    while placed < count and tries < limit:
        tries += 1
        px = rng.uniform(x0, x1)
        py = rng.uniform(y0, y1)
        ix, iy = int(u(px)), int(u(py))
        if ix < 0 or iy < 0 or ix >= S or iy >= S:
            continue
        if region[iy, ix] < 0.8:
            continue
        col = L.sample(ix, iy)
        if col is None:
            continue
        placed += 1
        c = np.clip(col * rng.uniform(lo, hi) + tint, 0.0, 1.0)
        rgb = (int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
        if flow is not None:
            ang = flow(px, py)
        else:
            ang = math.atan2(py - origin[1], px - origin[0])
        ang += rng.gauss(0.0, spread)
        ln = length * rng.uniform(0.5, 1.4)
        wd = width * rng.uniform(0.65, 1.35)
        cur = rng.gauss(0.0, curl)
        x, y = px, py
        pts = [(u(x), u(y))]
        for _ in range(taper):
            ang += cur
            x += math.cos(ang) * ln / taper
            y += math.sin(ang) * ln / taper
            pts.append((u(x), u(y)))
        for i in range(taper):
            ww = max(1, int(u(wd) * (1.0 - 0.8 * i / taper)))
            aa = int(255 * alpha * (1.0 - 0.55 * i / taper))
            d.line([pts[i], pts[i + 1]], fill=rgb + (aa,), width=ww)
    arr = np.asarray(lay, np.float32) / 255.0
    al = arr[..., 3]
    pm = arr[..., :3] * al[..., None]
    if soften:
        al = blurf(al, u(soften))
        pm = np.dstack([blurf(pm[..., i], u(soften)) for i in range(3)])
    if clip:
        al = al * region
        pm = pm * region[..., None]
    L.c = L.c * (1.0 - al[..., None]) + pm
    L.a = L.a * (1.0 - al) + al


def strand(d, pts, rgb, w0, a0):
    """Tapered polyline: thick and opaque at the root, fine at the tip."""
    n = len(pts) - 1
    for i in range(n):
        t = i / n
        w = max(1, int(u(w0) * (1.0 - 0.85 * t)))
        d.line([pts[i], pts[i + 1]], fill=rgb + (int(a0 * (1.0 - 0.5 * t)),), width=w)


def stamp(L, lay, sigma=1.2, region=None):
    """Composite an RGBA scratch layer onto a Layer, premultiplied."""
    arr = np.asarray(lay, np.float32) / 255.0
    al = blurf(arr[..., 3], u(sigma))
    pm = np.dstack([blurf(arr[..., i] * arr[..., 3], u(sigma)) for i in range(3)])
    if region is not None:
        al = al * region
        pm = pm * region[..., None]
    L.c = L.c * (1 - al[..., None]) + pm
    L.a = L.a * (1 - al) + al


def rotate_layer(L, angle, center):
    arr = np.concatenate([np.clip(L.c, 0, 1), np.clip(L.a, 0, 1)[..., None]], axis=2)
    img = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), "RGBA")
    img = img.rotate(angle, resample=Image.BICUBIC,
                     center=(u(center[0]), u(center[1])))
    a2 = np.asarray(img, np.float32) / 255.0
    out = Layer()
    out.c = np.ascontiguousarray(a2[..., :3])
    out.a = np.ascontiguousarray(a2[..., 3])
    return out


# ---------------------------------------------------------------- geometry

HC = (512.0, 408.0)          # head centre
TILT = 12.0                  # head tilt, degrees ccw

EYE_L = (416.0, 432.0)
EYE_R = (608.0, 432.0)
EYE_RX, EYE_RY = 68.0, 72.0

MUZ = (512.0, 564.0)
NOSE_C = (512.0, 540.0)


def head_mask():
    return blob([
        ("e", HC[0], HC[1], 246, 230, 0),
        ("e", HC[0], 338, 220, 190, 0),
        ("e", 426, 504, 128, 110, 0),
        ("e", 598, 504, 128, 110, 0),
        ("e", 512, 548, 156, 112, 0),
    ], smooth=20, soft=0.05)


def ear_masks():
    # ears: narrow at the crown, swinging out and tapering to a rounded tip
    left = blob([
        ("e", 356, 300, 62, 56, 24),
        ("e", 318, 382, 70, 76, 14),
        ("e", 296, 470, 72, 82, 6),
        ("e", 292, 556, 66, 72, 0),
        ("e", 300, 624, 50, 48, -8),
    ], smooth=22, soft=0.05)
    right = blob([
        ("e", 668, 300, 62, 56, -24),
        ("e", 706, 382, 70, 76, -14),
        ("e", 728, 470, 72, 82, -6),
        ("e", 732, 556, 66, 72, 0),
        ("e", 724, 624, 50, 48, 8),
    ], smooth=22, soft=0.05)
    return left, right


# ---------------------------------------------------------------- background

def draw_background(rng):
    C = Layer(fill=BG_MID)
    g = sstep((XX * 0.42 + YY * 0.72) / S, 0.05, 1.05)
    col = BG_LIGHT[None, None, :] * (1 - g[..., None]) + BG_DEEP[None, None, :] * g[..., None]
    C.put(np.ones((S, S), np.float32), col)

    # warm key glow behind the puppy's lit side
    d1 = np.sqrt((XX - u(280)) ** 2 + (YY - u(240)) ** 2) / u(700)
    C.add(np.clip(1.0 - d1, 0, 1) ** 2 * 0.13, BG_GLOW)

    # bokeh
    lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = dr(lay)
    for _ in range(54):
        bx = rng.uniform(-40, 1064)
        by = rng.uniform(-40, 860)
        r = rng.uniform(26, 110)
        warm = rng.random() < 0.6
        c = hexc("#fff2d2") if warm else hexc("#e8f3e4")
        # the orbs nearest the key light burn brightest
        near = max(0.0, 1.0 - math.hypot(bx - 280, by - 240) / 760.0)
        a = int(255 * rng.uniform(0.14, 0.30) * (0.55 + 0.75 * near))
        d.ellipse([u(bx - r), u(by - r), u(bx + r), u(by + r)],
                  fill=(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255), a))
    arr = np.asarray(lay, np.float32) / 255.0
    al = blurf(arr[..., 3], u(16))
    pm = np.dstack([blurf(arr[..., i] * arr[..., 3], u(16)) for i in range(3)])
    C.c = C.c * (1 - al[..., None]) + pm

    C.blur(6.5)  # depth of field
    return C


# ---------------------------------------------------------------- blanket

def draw_blanket(rng):
    B = Layer()
    top = [(-30, 884)]
    for i in range(13):
        x = -30 + i * 90
        top.append((x, 876 + 22 * math.sin(i * 0.9) - 12 * math.cos(i * 0.5)))
    top += [(1070, 884), (1070, 1060), (-30, 1060)]
    m = blob([("p", top)], smooth=9, soft=0.06)
    B.put(m, KNIT)

    # knit V-stitches
    lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = dr(lay)
    row = 0
    y = 848
    while y < 1060:
        step = 70
        off = (row % 2) * step * 0.5
        x = -40 + off
        while x < 1080:
            h = 38
            c = KNIT_DK * rng.uniform(0.92, 1.05)
            rgb = (int(np.clip(c[0], 0, 1) * 255), int(np.clip(c[1], 0, 1) * 255),
                   int(np.clip(c[2], 0, 1) * 255))
            lt = np.clip(KNIT * 1.12, 0, 1)
            lrgb = (int(lt[0] * 255), int(lt[1] * 255), int(lt[2] * 255))
            jx = rng.uniform(-4, 4)
            jy = rng.uniform(-3, 3)
            for a, b in ((0.0, 0.5), (0.5, 1.0)):
                p0 = (x + step * a + jx, y + jy)
                p1 = (x + step * (a + 0.25) + jx, y + h + jy)
                p2 = (x + step * b + jx, y + jy)
                d.line(bez(p0, p1, p2, 12), fill=rgb + (88,), width=int(u(7)))
                d.line(bez((p0[0], p0[1] - 8), (p1[0], p1[1] - 8), (p2[0], p2[1] - 8), 12),
                       fill=lrgb + (52,), width=int(u(5)))
            x += step
        y += 46
        row += 1
    stamp(B, lay, sigma=4.0, region=m)

    volume(B, m, r=40, amt_l=0.12, amt_s=0.34, lcol=hexc("#fff8ea"), scol=hexc("#ad8c69"),
           dist=26, occ=0.0)
    # soft roll highlight along the top edge
    edge = np.clip(blurf(m, u(10)) - blurf(m, u(34)), 0, 1) * m
    B.add(edge * 0.30, hexc("#fffaef"))
    # darken the deep bottom so the eye stays on the face
    g = sstep(YY / S, 0.88, 1.03)
    B.mul(g * 0.38 * m, hexc("#9b7c5e"))
    B.blur(1.6)
    return B, m


# ---------------------------------------------------------------- body

def draw_body(C, rng):
    body = blob([
        ("e", 512, 1000, 330, 270, 0),
        ("e", 344, 926, 168, 146, 14),
        ("e", 684, 930, 168, 146, -14),
        ("e", 512, 772, 198, 122, 0),
    ], smooth=22, soft=0.05)

    # contact shadow on the background
    sh = blurf(np.roll(body, int(u(10)), axis=0), u(30)) * 0.5
    C.mul(np.clip(sh - body, 0, 1), SHADOW)

    C.put(body, FUR * 0.93)
    volume(C, body, r=46, amt_l=0.16, amt_s=0.5, lcol=FUR_LIGHT, scol=FUR_DEEP,
           dist=30, occ=0.55, occ_r=70, ocol=FUR_DARK)
    # chest is in shade below the head
    C.mul(np.clip(blurf(np.roll(head_mask(), int(u(26)), axis=0), u(34)) * 0.85, 0, 1) * body,
          hexc("#9a6b42"))

    # a soft cream blaze down the chest, for something other than flat tan
    blaze = blob([
        ("e", 512, 836, 74, 92, 0),
        ("e", 512, 776, 54, 48, 0),
    ], smooth=22, soft=0.07)
    C.add(blurf(blaze, u(20)) * body * 0.26, FUR_CREAM)

    def flow(px, py):
        return math.atan2(py - 700.0, (px - 512.0) * 0.5) + 0.25 * math.sin(py * 0.02)

    fur(C, body, 4200, rng, flow=flow, length=30, width=3.0, spread=0.26, curl=0.05,
        lo=0.84, hi=1.16, alpha=0.5, box=(200, 700, 824, 1030), soften=0.9)
    fur(C, body, 1500, rng, flow=flow, length=22, width=2.0, spread=0.3, curl=0.04,
        lo=1.05, hi=1.3, alpha=0.4, box=(240, 720, 790, 980), soften=0.8)
    return body


# ---------------------------------------------------------------- scarf

def draw_scarf(C, rng):
    band = blob([
        ("e", 512, 702, 158, 40, 0),
        ("e", 410, 716, 68, 40, 18),
        ("e", 614, 712, 68, 40, -18),
    ], smooth=16, soft=0.05)
    tail = blob([
        ("e", 632, 748, 38, 32, -30),
        ("e", 658, 802, 38, 42, -14),
        ("e", 666, 852, 34, 38, -6),
    ], smooth=20, soft=0.05)
    sc = np.clip(band + tail, 0, 1)

    C.mul(np.clip(blurf(np.roll(sc, int(u(12)), axis=0), u(22)) - sc, 0, 1) * 0.6, SHADOW)
    C.put(sc, SCARF)

    # ribbing
    lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = dr(lay)
    dk = (int(SCARF_DK[0] * 255), int(SCARF_DK[1] * 255), int(SCARF_DK[2] * 255), 135)
    lt = np.clip(SCARF_LT * 1.04, 0, 1)
    lrgb = (int(lt[0] * 255), int(lt[1] * 255), int(lt[2] * 255), 110)
    for i in range(38):
        x = 336 + i * 9.6
        d.line(bez((x, 648), (x - 3, 712), (x - 7, 776), 10), fill=dk, width=int(u(3.0)))
        d.line(bez((x + 4, 648), (x + 1, 712), (x - 3, 776), 10), fill=lrgb, width=int(u(1.8)))
    for i in range(14):
        y = 744 + i * 9.6
        d.line([(u(614), u(y)), (u(700), u(y + 7))], fill=dk, width=int(u(3.0)))
        d.line([(u(614), u(y + 4)), (u(700), u(y + 11))], fill=lrgb, width=int(u(1.8)))
    stamp(C, lay, sigma=1.6, region=sc)

    volume(C, sc, r=26, amt_l=0.3, amt_s=0.45, lcol=SCARF_LT, scol=hexc("#5f2514"),
           dist=18, occ=0.4, occ_r=34, ocol=SCARF_DK)

    # crease where the tail tucks under the band
    C.mul(np.clip(blurf(band, u(14)) - band, 0, 1) * tail * 0.75, hexc("#6a2c18"))
    return sc


# ---------------------------------------------------------------- paws

def draw_paw(C, cx, cy, w, h, rot, rng):
    m = blob([
        ("e", cx, cy, w, h, rot),
        ("e", cx - w * 0.52, cy + h * 0.52, w * 0.40, h * 0.40, rot),
        ("e", cx + w * 0.08, cy + h * 0.68, w * 0.44, h * 0.42, rot),
        ("e", cx + w * 0.62, cy + h * 0.44, w * 0.36, h * 0.38, rot),
    ], smooth=14, soft=0.05)

    sh = np.clip(blurf(np.roll(np.roll(m, int(u(22)), axis=0), int(u(10)), axis=1), u(26)) - m, 0, 1)
    C.mul(sh * 0.72, SHADOW)
    C.put(m, hexc("#e7c89c"))
    volume(C, m, r=24, amt_l=0.14, amt_s=0.50, lcol=hexc("#fdf0d8"), scol=hexc("#9d6f45"),
           dist=16, occ=0.55, occ_r=30, ocol=hexc("#b07f55"))

    # each toe keeps a little dome of its own
    for ox, oy, rr in ((-0.52, 0.52, 0.40), (0.08, 0.68, 0.44), (0.62, 0.44, 0.36)):
        t = blob([("e", cx + w * ox, cy + h * oy, w * rr, h * rr, rot)], smooth=8, soft=0.06) * m
        volume(C, t, r=12, amt_l=0.14, amt_s=0.0, lcol=hexc("#fff3dd"), scol=FUR_DARK, dist=8)

    def flow(px, py):
        return math.atan2(py - (cy - h * 1.2), (px - cx) * 0.6)

    fur(C, m, 1400, rng, flow=flow, length=18, width=2.2, spread=0.22, curl=0.03,
        lo=0.9, hi=1.14, alpha=0.5,
        box=(cx - w * 1.4, cy - h * 1.3, cx + w * 1.4, cy + h * 1.5), soften=0.7)
    # fluffy rim that breaks the paw outline
    fur(C, m, 800, rng, flow=lambda px, py: math.atan2(py - (cy - h * 0.25), px - cx),
        length=15, width=1.9, spread=0.4, curl=0.02, lo=0.94, hi=1.12, alpha=0.55,
        box=(cx - w * 1.3, cy - h * 1.2, cx + w * 1.3, cy + h * 1.4), soften=0.6,
        clip=False)

    # toe creases last, so the fur does not swallow them
    lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = dr(lay)
    for ox in (-0.26, 0.34):
        d.line(bez((cx + w * ox, cy + h * 0.34), (cx + w * ox * 1.06, cy + h * 0.66),
                   (cx + w * ox * 1.10, cy + h * 0.98), 16),
               fill=(120, 80, 48, 225), width=int(u(5.0)))
    stamp(C, lay, sigma=2.6, region=m)
    return m


# ---------------------------------------------------------------- eyes

def draw_eye(L, cx, cy, rx, ry, tilt, rng):
    """A round puppy eye: warm brown iris, big soft pupil, one dominant
    catchlight up-left and a bounce crescent low down."""
    dist = np.sqrt(((XX - u(cx)) / u(rx)) ** 2 + ((YY - u(cy)) / u(ry)) ** 2)

    # socket shadow in the fur
    m = mask()
    dr(m).polygon(epoly(cx, cy + 10, rx * 1.5, ry * 1.42, tilt), fill=255)
    L.mul(blurf(f(m), u(26)) * 0.20, hexc("#90603a"))

    # eye opening: round, with a sliver of upper lid over it
    m = mask()
    dr(m).polygon(epoly(cx, cy, rx, ry, tilt), fill=255)
    lid = mask()
    dr(lid).polygon(epoly(cx, cy - ry * 1.60, rx * 1.6, ry * 0.68, tilt), fill=255)
    lidf = f(lid)
    eye = np.clip(f(m) - lidf, 0.0, 1.0)

    # iris: warm brown, lighter towards the bottom where the light bounces in
    gy = np.clip((YY - u(cy - ry)) / u(2 * ry), 0, 1)[..., None]
    gy = gy * gy
    iris = EYE_TOP[None, None, :] * (1 - gy) + EYE_BOT[None, None, :] * gy
    L.put(eye, iris)

    # iris fibres
    lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = dr(lay)
    for i in range(72):
        a = 2 * math.pi * i / 72 + rng.uniform(-0.03, 0.03)
        r0, r1 = 0.46 + rng.uniform(-0.05, 0.05), 0.97
        d.line([(u(cx + math.cos(a) * rx * r0), u(cy + math.sin(a) * ry * r0)),
                (u(cx + math.cos(a) * rx * r1), u(cy + math.sin(a) * ry * r1))],
               fill=(214, 150, 78, 70), width=int(u(2.0)))
    arr = np.asarray(lay, np.float32) / 255.0
    al = blurf(arr[..., 3], u(1.6)) * eye
    pm = np.dstack([blurf(arr[..., i] * arr[..., 3], u(1.6)) for i in range(3)]) * eye[..., None]
    L.c = L.c * (1 - al[..., None]) + pm

    # limbal ring: dark only right at the rim
    L.mul(sstep(dist, 0.80, 1.02) * eye * 0.45, hexc("#2a1409"))

    # pupil, soft-edged
    p = mask()
    dr(p).polygon(epoly(cx, cy + ry * 0.06, rx * 0.40, ry * 0.42, tilt), fill=255)
    pf = blurf(f(p), u(6))
    L.put(pf * 0.92 * eye, PUPIL)

    # bounce light low in the eye, and lid shadow across the top
    bounce = ringf(dist, 0.70, 0.22) * sstep(gy[..., 0], 0.5, 0.95) * eye
    L.add(bounce * 0.30, BOUNCE)
    # shadow the lid casts: a smooth falloff from the top, never a hard edge
    lidsh = (1.0 - sstep(YY, u(cy - ry * 1.05), u(cy - ry * 0.18))) * eye
    L.mul(lidsh * 0.34, hexc("#39200f"))

    # a wet warm glow low in the iris, under the catchlight
    L.add(ringf(dist, 0.52, 0.26) * sstep(gy[..., 0], 0.5, 1.0) * eye * 0.20, hexc("#d9913c"))

    # catchlight: small and soft, straddling the pupil edge up-left
    h = mask()
    dr(h).polygon(epoly(cx - rx * 0.28, cy - ry * 0.30, rx * 0.23, ry * 0.20, 26), fill=255)
    L.put(np.clip(blurf(f(h), u(3.0)) * eye * 0.97, 0, 1), hexc("#fffefa"))
    L.add(blurf(f(h), u(16)) * eye * 0.22, hexc("#ffffff"))
    # small cool reflection opposite it, and a pinpoint sparkle
    h2 = mask()
    dr(h2).polygon(epoly(cx + rx * 0.36, cy + ry * 0.32, rx * 0.13, ry * 0.11, -20), fill=255)
    L.put(blurf(f(h2), u(2.4)) * eye * 0.55, hexc("#f2fbff"))
    h3 = mask()
    dr(h3).polygon(epoly(cx + rx * 0.10, cy - ry * 0.52, rx * 0.07, ry * 0.06, 0), fill=255)
    L.put(blurf(f(h3), u(1.8)) * eye * 0.5, hexc("#ffffff"))

    # soft lid line over the top of the eye only
    lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = dr(lay)
    out = epoly(cx, cy, rx * 1.01, ry * 1.01, tilt, 180)
    n = len(out)
    arc = [out[(i + int(n * 0.56)) % n] for i in range(int(n * 0.40))]
    d.line(arc, fill=(92, 58, 38, 170), width=int(u(4.5)), joint="curve")
    arr = np.asarray(lay, np.float32) / 255.0
    al = blurf(arr[..., 3], u(3.0))
    pm = np.dstack([blurf(arr[..., i] * arr[..., 3], u(3.0)) for i in range(3)])
    L.c = L.c * (1 - al[..., None]) + pm

    # lower-lid light
    ll = mask()
    dr(ll).polygon(epoly(cx, cy + ry * 1.14, rx * 0.86, ry * 0.24, tilt), fill=255)
    L.add(blurf(f(ll), u(10)) * 0.26, FUR_TIP)
    return eye


# ---------------------------------------------------------------- muzzle & nose

def draw_face(L, rng):
    cx, cy = MUZ

    # lighter muzzle patch
    muz = blob([
        ("e", cx, cy, 128, 86, 0),
        ("e", cx - 62, cy - 6, 72, 68, 0),
        ("e", cx + 62, cy - 6, 72, 68, 0),
        ("e", cx, 492, 36, 56, 0),
    ], smooth=20, soft=0.07)
    muzs = blurf(muz, u(14))
    L.add(muzs * 0.22, FUR_CREAM)
    volume(L, muz, r=22, amt_l=0.2, amt_s=0.0, lcol=FUR_TIP, scol=FUR_DARK, dist=14)
    # crease where the muzzle meets the cheeks
    L.mul(np.clip(blurf(muz, u(8)) - blurf(muz, u(26)), 0, 1) * 0.35, hexc("#b5814f"))
    # the muzzle stands proud of the face: shadow cast below it
    L.mul(np.clip(blurf(np.roll(muz, int(u(16)), axis=0), u(18)) - muz, 0, 1) * 0.40,
          hexc("#a06c38"))

    # brow patches (gives expression)
    for bx in (436, 592):
        b = mask()
        dr(b).polygon(epoly(bx, 348, 60, 34, 10 if bx < 512 else -10), fill=255)
        L.add(blurf(f(b), u(20)) * 0.17, FUR_TIP)

    # blush
    for bx in (366, 660):
        b = mask()
        dr(b).polygon(epoly(bx, 520, 68, 46, 0), fill=255)
        L.mul(blurf(f(b), u(26)) * 0.3, BLUSH)

    # eyes
    draw_eye(L, EYE_L[0], EYE_L[1], EYE_RX, EYE_RY, -6, rng)
    draw_eye(L, EYE_R[0], EYE_R[1], EYE_RX, EYE_RY, 6, rng)

    # nose
    nx, ny = NOSE_C
    w, h = 46.0, 34.0
    m = mask()
    d = dr(m)
    d.polygon(epoly(nx - w * 0.44, ny - h * 0.26, w * 0.62, h * 0.66, 0), fill=255)
    d.polygon(epoly(nx + w * 0.44, ny - h * 0.26, w * 0.62, h * 0.66, 0), fill=255)
    d.polygon([(u(nx - w * 0.98), u(ny - h * 0.2)), (u(nx + w * 0.98), u(ny - h * 0.2)),
               (u(nx), u(ny + h * 1.1))], fill=255)
    nose = sstep(blurf(f(m), u(7)), 0.42, 0.58)
    L.mul(np.clip(blurf(np.roll(nose, int(u(6)), axis=0), u(12)) - nose, 0, 1) * 0.5, hexc("#7a5030"))
    L.put(nose, NOSE)
    volume(L, nose, r=11, amt_l=0.45, amt_s=0.5, lcol=NOSE_HI, scol=hexc("#1d0f10"),
           dist=8, occ=0.35, occ_r=14, ocol=hexc("#241316"))
    # nostrils
    for sx in (-1, 1):
        q = mask()
        dr(q).polygon(epoly(nx + sx * w * 0.47, ny + h * 0.1, w * 0.17, h * 0.3, sx * 22), fill=255)
        L.mul(blurf(f(q), u(3.0)) * 0.8 * nose, hexc("#140a0c"))
    # wet specular
    for (ox, oy, rr, al) in [(-0.34, -0.42, 0.26, 0.9), (0.3, -0.3, 0.14, 0.55)]:
        q = mask()
        dr(q).polygon(epoly(nx + w * ox, ny + h * oy, w * rr, h * rr * 0.8, 20), fill=255)
        L.put(blurf(f(q), u(2.4)) * nose * al, hexc("#fff8ee"))
    L.add(ringf(np.sqrt(((XX - u(nx)) / u(w)) ** 2 + ((YY - u(ny)) / u(h)) ** 2), 0.95, 0.12)
          * nose * 0.3, hexc("#c89a86"))

    # philtrum + mouth
    lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = dr(lay)
    d.line(bez((nx, ny + h * 0.95), (nx, ny + 30), (nx, ny + 54), 20),
           fill=(96, 60, 44, 190), width=int(u(5)))
    arr = np.asarray(lay, np.float32) / 255.0
    al = blurf(arr[..., 3], u(2.2))
    pm = np.dstack([blurf(arr[..., i] * arr[..., 3], u(2.2)) for i in range(3)])
    L.c = L.c * (1 - al[..., None]) + pm

    my = ny + 54
    # little tongue tip
    t = blob([("e", nx + 2, my + 23, 33, 25, 0)], smooth=8, soft=0.07)
    t = t * sstep(YY, u(my - 2), u(my + 8))
    L.put(t, TONGUE)
    volume(L, t, r=8, amt_l=0.35, amt_s=0.3, lcol=hexc("#f6b9b8"), scol=hexc("#a9565f"),
           dist=6, occ=0.4, occ_r=12, ocol=hexc("#9c4a53"))
    tl = mask()
    dr(tl).polygon(epoly(nx + 2, my + 26, 3, 16, 0), fill=255)
    L.mul(blurf(f(tl), u(2.5)) * t * 0.5, hexc("#b4616a"))

    lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = dr(lay)
    # a clear smile: the corners sweep up past the dip
    d.line(bez((nx, my - 2), (nx - 40, my + 26), (nx - 78, my - 10), 28),
           fill=(58, 33, 26, 248), width=int(u(7)), joint="curve")
    d.line(bez((nx, my - 2), (nx + 40, my + 26), (nx + 78, my - 10), 28),
           fill=(58, 33, 26, 248), width=int(u(7)), joint="curve")
    arr = np.asarray(lay, np.float32) / 255.0
    al = blurf(arr[..., 3], u(1.3))
    pm = np.dstack([blurf(arr[..., i] * arr[..., 3], u(1.3)) for i in range(3)])
    L.c = L.c * (1 - al[..., None]) + pm

    # whisker dots
    lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = dr(lay)
    for sx in (-1, 1):
        for i in range(5):
            px = nx + sx * (54 + (i % 3) * 20) + rng.uniform(-5, 5)
            py = my - 18 + (i // 3) * 18 + rng.uniform(-5, 5)
            r = 3.0
            d.ellipse([u(px - r), u(py - r), u(px + r), u(py + r)], fill=(150, 108, 78, 120))
    arr = np.asarray(lay, np.float32) / 255.0
    al = blurf(arr[..., 3], u(2.0))
    pm = np.dstack([blurf(arr[..., i] * arr[..., 3], u(2.0)) for i in range(3)])
    L.c = L.c * (1 - al[..., None]) + pm

    # cheek puffs either side of the smile, and a lit chin
    for sx in (-1, 1):
        q = mask()
        dr(q).polygon(epoly(nx + sx * 84, my + 6, 42, 30, sx * 12), fill=255)
        L.add(blurf(f(q), u(16)) * 0.16, FUR_TIP)
    ch = mask()
    dr(ch).polygon(epoly(512, 622, 76, 36, 0), fill=255)
    L.add(blurf(f(ch), u(22)) * 0.22, FUR_TIP)


# ---------------------------------------------------------------- head

def draw_head(rng):
    H = Layer()
    hm = head_mask()
    left, right = ear_masks()

    H.put(hm, FUR)
    volume(H, hm, r=58, amt_l=0.14, amt_s=0.56, lcol=FUR_LIGHT, scol=FUR_DEEP,
           dist=40, occ=0.62, occ_r=92, ocol=FUR_DARK)
    # forehead glow
    g = np.sqrt((XX - u(420)) ** 2 + (YY - u(320)) ** 2) / u(300)
    H.add(np.clip(1 - g, 0, 1) ** 2 * 0.10 * hm, FUR_LIGHT)

    def hflow(px, py):
        return math.atan2(py - 300.0, (px - 512.0) * 0.75) + 0.3 * math.sin(px * 0.013)

    fur(H, hm, 15000, rng, flow=hflow, length=19, width=2.4, spread=0.2, curl=0.055,
        lo=0.84, hi=1.18, alpha=0.44, box=(250, 170, 780, 670), soften=0.8)
    fur(H, hm, 5000, rng, flow=hflow, length=13, width=1.9, spread=0.26, curl=0.05,
        lo=1.04, hi=1.2, alpha=0.32, box=(270, 180, 760, 610), soften=0.7)

    draw_face(H, rng)

    # ---- ears: warmer and deeper than the face, so they sit behind the cheeks
    for side, em in (("l", left), ("r", right)):
        # contact shadow the ear casts on the cheek underneath it
        H.mul(np.clip(blurf(em, u(20)) - em, 0, 1) * 0.6, hexc("#6b4221"))
        H.put(em, FUR * 0.80)
        volume(H, em, r=30, amt_l=0.18, amt_s=0.56, lcol=FUR_LIGHT, scol=FUR_DEEP,
               dist=22, occ=0.62, occ_r=48, ocol=FUR_DEEP)
        # the ear is darkest where it tucks under the head
        H.mul(blurf(hm, u(18)) * em * 0.30, hexc("#7b4a24"))
        ox = 300.0 if side == "l" else 724.0
        fur(H, em, 5200, rng,
            flow=lambda px, py, ox=ox: math.atan2(py - 300.0, (px - ox) * 0.3) + 0.18 * math.sin(py * 0.016),
            length=22, width=2.4, spread=0.16, curl=0.05, lo=0.84, hi=1.16, alpha=0.46,
            box=(200, 240, 830, 690), soften=0.8)
        # light down the front edge of the ear
        edge = np.clip(blurf(em, u(8)) - blurf(em, u(30)), 0, 1) * em
        H.add(edge * 0.22, FUR_LIGHT)
        # the tip falls away into shadow, and the thin lower edge glows warm
        H.mul(sstep(YY, u(470), u(680)) * em * 0.22, hexc("#8a5b2e"))
        H.add(edge * sstep(YY, u(500), u(650)) * 0.26, hexc("#f0b98a"))

    # fluffy silhouette: strands that break the outline
    full = np.clip(hm + left + right, 0, 1)
    fur(H, full, 7500, rng,
        flow=lambda px, py: math.atan2(py - 400.0, px - 512.0) + 0.0,
        length=13, width=2.0, spread=0.42, curl=0.02, lo=0.95, hi=1.18, alpha=0.5,
        box=(230, 170, 800, 680), soften=0.6, clip=False)

    # a cowlick on the crown, because every puppy has one
    lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = dr(lay)
    for x0, dx, ln, w in ((476, -40, 58, 10.0), (500, -12, 76, 11.0), (524, 20, 66, 10.0),
                          (548, 48, 46, 8.0)):
        c = FUR * rng.uniform(1.02, 1.12)
        rgb = tuple(int(np.clip(v, 0, 1) * 255) for v in c)
        strand(d, bez((x0, 186), (x0 + dx * 0.35, 186 - ln * 0.72), (x0 + dx, 186 - ln), 14),
               rgb, w, 235)
    stamp(H, lay, sigma=0.9)

    # rim light from behind right
    rim = np.clip(blurf(full, u(6)) - blurf(np.roll(np.roll(full, int(u(8)), axis=0),
                                                    int(u(-10)), axis=1), u(6)), 0, 1) * full
    H.add(rim * 0.42, RIM)
    return H, full


# ---------------------------------------------------------------- main

def render():
    rng = random.Random(20261206)
    C = draw_background(rng)
    body = draw_body(C, rng)
    draw_scarf(C, rng)

    H, hull = draw_head(rng)
    HR = rotate_layer(H, TILT, HC)
    # drop shadow of the head onto the chest / scarf
    hs = blurf(np.roll(HR.a, int(u(18)), axis=0), u(26))
    C.mul(np.clip(hs - HR.a, 0, 1) * 0.5, SHADOW)
    C.over(HR)

    B, bm = draw_blanket(rng)
    C.over(B)
    # the blanket lies in the puppy's shadow where he leans into it
    C.mul(blurf(body, u(34)) * bm * 0.13, SHADOW)

    draw_paw(C, 410, 886, 84, 68, -6, rng)
    draw_paw(C, 604, 896, 84, 68, 5, rng)

    # ---- grade
    img = np.clip(C.c, 0, 1)
    lum = img.max(axis=2)
    hl = np.clip((lum - 0.88) / 0.12, 0, 1)
    bloom = np.dstack([blurf(img[..., i] * hl, u(16)) for i in range(3)])
    img = np.clip(img + bloom * 0.10, 0, 1)
    img = np.clip((img - 0.5) * 1.06 + 0.5 + 0.008, 0, 1)
    g = img.mean(axis=2, keepdims=True)
    img = np.clip(g + (img - g) * 1.20, 0, 1)
    d = np.sqrt(((XX - u(512)) / u(640)) ** 2 + ((YY - u(512)) / u(640)) ** 2)
    img *= (1 - np.clip(d - 0.56, 0, 1) ** 2 * 0.48)[..., None]

    out = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")
    # crop in slightly, framing the face a little above centre
    half = int(S / (2 * ZOOM))
    ccx, ccy = int(u(512)), int(u(530))
    box = (max(0, ccx - half), max(0, ccy - half),
           min(S, ccx + half), min(S, ccy + half))
    out = out.resize((FINAL, FINAL), Image.LANCZOS, box=box)

    base = np.asarray(out, np.float32)
    path = os.path.join(ROOT, "entry.png")

    # A little grain keeps the paint from looking plasticky, but it is also
    # what costs the most bytes: back it off until the file clears the gate.
    for grain in (0.6, 0.35, 0.2, 0.0):
        nr = np.random.default_rng(7)
        a = base + nr.normal(0.0, grain, (FINAL, FINAL, 1)) if grain else base
        out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")
        out.save(path, "PNG", optimize=True)
        size = os.path.getsize(path)
        if size <= LIMIT:
            break
    out.resize((300, 300), Image.LANCZOS).save(os.path.join(ROOT, "preview_300.png"), "PNG")
    print("wrote", path, out.size, size, "bytes, grain", grain)


if __name__ == "__main__":
    render()
