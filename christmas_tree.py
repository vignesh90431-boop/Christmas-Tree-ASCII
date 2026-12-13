"""ASCII Christmas tree: a rotating 3D point cloud drawn as coloured monospace glyphs.

    python christmas_tree.py                      # live window
    python christmas_tree.py --record tree.mp4    # headless, 20 s at 30 fps
    python christmas_tree.py --record wall.mp4 --wallpaper   # 4K seamless 40 s loop
"""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

if "--record" in sys.argv:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

TAU = 2 * np.pi

# world: tree stands on the y axis
GROUND, Y0, Y1 = -0.98, -0.80, 0.86
RMAX = 0.58

# palette
RED = (0.95, 0.12, 0.10)
GOLD = (1.00, 0.76, 0.22)
SILVER = (0.86, 0.88, 0.95)
BLUE = (0.15, 0.38, 1.00)
GREEN_BOX = (0.10, 0.72, 0.25)
WARM = (1.00, 0.84, 0.55)
WHITE = (1.00, 1.00, 1.00)
BARK = (0.45, 0.27, 0.12)

# timeline, seconds
T_GROW = (0.4, 6.5)
T_GARLAND = (6.5, 8.8)
T_BALLS = (8.0, 10.5)
T_LIGHTS = (9.0, 11.5)
T_GIFTS = (10.0, 12.0)
T_STAR = 12.0
T_MSG = 13.0
SPIN = TAU / 20                      # one turn every 20 s
LOOP = None                          # seconds; when set, every periodic motion repeats exactly

# camera
SCALE, HORIZON, CAM, TILT = 28.0, 0.45, 4.0, 0.22
LIGHT = np.array([-0.5, 0.6, -0.65]) / np.linalg.norm([-0.5, 0.6, -0.65])

MESSAGE = " ".join("MERRY CHRISTMAS 2026").replace("   ", "     ")

NEEDLE, SNOW, TRUNK, GARLAND, BALL, BULB, GIFT, RIBBON, FLOOR = range(9)
RAMPS = {
    NEEDLE: ".:-~=+*xv%&#@W",
    SNOW: "-=+*#W@",
    TRUNK: ".:=#%",
    GARLAND: "-~=*@",
    BALL: ".:o%&@",
    BULB: "oO0@",
    GIFT: ".-=+#%@",
    RIBBON: "+xX#",
    FLOOR: "..-",
}
LEVELS = 16
RAMP = np.zeros((len(RAMPS), LEVELS), np.int32)
for _k, _r in RAMPS.items():
    RAMP[_k] = [ord(_r[int(j * len(_r) / LEVELS)]) for j in range(LEVELS)]
BULB_PTS = 16


def hz(w):
    # snap an angular frequency so it completes whole cycles in LOOP
    return w if not LOOP else max(1, round(w * LOOP / TAU)) * TAU / LOOP


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def pop(x):
    # ease-out-back: 0 -> overshoot -> 1
    x = np.clip(x, 0, 1) - 1
    return 1 + 2.7 * x ** 3 + 1.7 * x ** 2


def envelope(y):
    u = np.clip((y - Y0) / (Y1 - Y0), 0, 1)
    return RMAX * (1 - u) ** 1.05


def grow_time(y):
    return T_GROW[0] + (T_GROW[1] - T_GROW[0]) * np.clip((y - GROUND) / (Y1 - GROUND), 0, 1)


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.cos(phi), np.sin(th) * np.sin(phi)], 1)


class Parts:
    """Accumulates point chunks, then freezes them into flat arrays."""

    FIELDS = ("pos", "nrm", "col", "kind", "t0", "gain", "centre", "phase", "pop")

    def __init__(self):
        self.chunks = {f: [] for f in self.FIELDS}

    def add(self, pos, nrm, col, kind, t0, gain=1.0, centre=None, phase=0.0, pop=False):
        n = len(pos)
        full = lambda v, w: np.broadcast_to(np.asarray(v, float), (n, w) if w else (n,))
        self.chunks["pos"].append(np.asarray(pos, float))
        self.chunks["nrm"].append(unit(full(nrm, 3)))
        self.chunks["col"].append(full(col, 3))
        self.chunks["kind"].append(full(kind, 0).astype(np.int32))
        self.chunks["t0"].append(full(t0, 0))
        self.chunks["gain"].append(full(gain, 0))
        self.chunks["centre"].append(np.asarray(pos, float) if centre is None else full(centre, 3))
        self.chunks["phase"].append(full(phase, 0))
        self.chunks["pop"].append(full(pop, 0).astype(bool))

    def freeze(self, rng):
        for f in self.FIELDS:
            setattr(self, f, np.concatenate(self.chunks[f]))
        self.jitter = rng.normal(0, 1, len(self.pos))
        del self.chunks
        return self


def box(rng, w, h, d, m, rib=0.022):
    """Points on a box surface (base at y=0) plus a ribbon mask and a two-loop bow."""
    areas = np.array([w * d, w * d, h * d, h * d, w * h, w * h])
    face = rng.choice(6, m, p=areas / areas.sum())
    a, b = rng.random(m) - 0.5, rng.random(m) - 0.5
    p, n = np.zeros((m, 3)), np.zeros((m, 3))
    for f, (pf, nf) in enumerate([
        (lambda: (a * w, np.full(m, h), b * d), (0, 1, 0)),
        (lambda: (a * w, np.zeros(m), b * d), (0, -1, 0)),
        (lambda: (np.full(m, w / 2), (a + 0.5) * h, b * d), (1, 0, 0)),
        (lambda: (np.full(m, -w / 2), (a + 0.5) * h, b * d), (-1, 0, 0)),
        (lambda: (a * w, (b + 0.5) * h, np.full(m, d / 2)), (0, 0, 1)),
        (lambda: (a * w, (b + 0.5) * h, np.full(m, -d / 2)), (0, 0, -1)),
    ]):
        sel = face == f
        p[sel] = np.stack(pf(), 1)[sel]
        n[sel] = nf
    ribbon = (np.abs(p[:, 0]) < rib) | (np.abs(p[:, 2]) < rib)
    # bow: two loops standing on the lid
    k = rng.random(120)
    side = np.where(k < 0.5, -1, 1)
    ang = TAU * rng.random(120)
    bow = np.stack([side * (0.03 + 0.03 * np.cos(ang)), h + 0.03 + 0.03 * np.sin(ang), np.zeros(120)], 1)
    bown = np.stack([np.cos(ang) * side, np.sin(ang), np.full(120, -0.4)], 1)
    return (np.concatenate([p, bow]), np.concatenate([n, bown]),
            np.concatenate([ribbon, np.ones(120, bool)]))


def build(cols=None, rows=None):
    rng = np.random.default_rng(7)
    q = Parts()
    tips = []

    # needles: whorls of drooping branches, denser and longer at the bottom
    for i, y in enumerate(np.linspace(Y0 + 0.02, Y1 - 0.06, 24)):
        u = (y - Y0) / (Y1 - Y0)
        R = envelope(y) + 0.05
        nb = int(6 + 12 * (1 - u))
        for b in range(nb):
            a = TAU * (b + 0.5 * rng.random()) / nb + i * 0.77
            L = R * rng.uniform(0.85, 1.08)
            n = int(60 + 380 * L)
            s = rng.random(n) ** 0.65                                    # 0 trunk .. 1 tip
            d = np.array([np.cos(a), 0, np.sin(a)])
            side = np.array([-np.sin(a), 0, np.cos(a)])
            spread = (0.025 + 0.09 * s) * rng.normal(0, 1, n)
            sl = s * L
            p = d * sl[:, None] + side * spread[:, None]
            p[:, 1] = y + 0.06 * sl - 0.20 * sl ** 2 + 0.012 * rng.normal(0, 1, n)
            nrm = unit(d * 0.75 + np.array([0, 0.55, 0]) + 0.3 * rng.normal(0, 1, (n, 3)))
            ao = (0.55 + 0.45 * s ** 1.3) * rng.uniform(0.75, 1.1, n)
            snow = (s > 0.5) & (rng.random(n) < 0.06 * s) & (nrm[:, 1] > 0.5)
            green = np.array([0.10, 0.48, 0.18]) + rng.random((n, 1)) * np.array([0.12, 0.38, 0.14])
            q.add(p, nrm, np.where(snow[:, None], WHITE, green), np.where(snow, SNOW, NEEDLE),
                  grow_time(p[:, 1]), gain=np.where(snow, 1.0, ao))
            tl = 0.93 * L
            tips.append(d * tl + [0, y + 0.06 * tl - 0.20 * tl ** 2, 0])

    # dark inner cone so nothing shows through the branches
    m = 16000
    y = Y0 + (Y1 - 0.1 - Y0) * rng.random(m)
    phi = rng.random(m) * TAU
    out = np.stack([np.cos(phi), np.full(m, 0.3), np.sin(phi)], 1)
    r = 0.8 * envelope(y)
    q.add(np.stack([np.cos(phi) * r, y, np.sin(phi) * r], 1), out, (0.12, 0.55, 0.20), NEEDLE,
          grow_time(y), gain=0.8)

    # trunk
    m = 1500
    y, phi = GROUND + rng.random(m) * (Y0 + 0.1 - GROUND), rng.random(m) * TAU
    n = np.stack([np.cos(phi), np.zeros(m), np.sin(phi)], 1)
    q.add(n * 0.075 + np.stack([np.zeros(m), y, np.zeros(m)], 1), n, BARK, TRUNK, grow_time(y))

    # snowy floor disc
    m = 2500
    r, phi = 1.25 * np.sqrt(rng.random(m)), rng.random(m) * TAU
    q.add(np.stack([np.cos(phi) * r, np.full(m, GROUND), np.sin(phi) * r], 1), (0, 1, 0),
          (0.42, 0.45, 0.58), FLOOR, 0.0, gain=0.45)

    # tinsel garland: a gold spiral drooping in swags between hanging points
    u = np.linspace(0, 1, 2600)
    turns = 3.6
    yg = Y0 + 0.15 + (Y1 - Y0 - 0.45) * u
    ag = TAU * turns * u + 0.9
    swag = -0.07 * np.abs(np.sin(ag * 2.5))
    rg = envelope(yg) + 0.07
    line = np.stack([np.cos(ag) * rg, yg + swag, np.sin(ag) * rg], 1)
    for _ in range(4):
        nrm = np.stack([np.cos(ag), np.full_like(u, 0.3), np.sin(ag)], 1) + 0.6 * rng.normal(0, 1, (len(u), 3))
        q.add(line + 0.016 * rng.normal(0, 1, line.shape), nrm, GOLD, GARLAND,
              T_GARLAND[0] + u * (T_GARLAND[1] - T_GARLAND[0]), phase=rng.random(len(u)) * TAU)

    # baubles: mostly red, some gold and silver
    sphere = fib_sphere(160)
    for k in range(34):
        u = (k + rng.random()) / 34
        y = Y0 + 0.08 + u * (Y1 - Y0 - 0.38)
        a = k * 2.39996 + rng.random() * 0.4
        c = np.array([np.cos(a), 0, np.sin(a)]) * envelope(y) + [0, y - 0.03, 0]
        rad = 0.058 + 0.032 * (1 - u)
        colour = RED if k % 2 == 0 else (GOLD if k % 4 == 1 else SILVER)
        q.add(c + sphere * rad, sphere, colour, BALL,
              T_BALLS[0] + u * (T_BALLS[1] - T_BALLS[0]) + 0.3 * rng.random(), centre=c, pop=True)

    # fairy lights on the branch tips
    tips = np.array(tips)
    pick = rng.choice(len(tips), min(170, len(tips)), replace=False)
    bulb = fib_sphere(BULB_PTS)
    light_t0 = T_LIGHTS[0] + rng.random(len(pick)) * (T_LIGHTS[1] - T_LIGHTS[0])
    for c, t0 in zip(tips[pick], light_t0):
        colour = WARM if rng.random() < 0.6 else [RED, GOLD, BLUE, GREEN_BOX, WHITE][rng.integers(5)]
        q.add(c + bulb * 0.03, bulb, colour, BULB, t0, centre=c, phase=rng.random() * TAU, pop=True)

    # presents: boxes with a crossed ribbon and a bow
    gifts = [(0.3, 0.66, 0.24, 0.28, 0.24, 0.4, RED, GOLD), (1.5, 0.62, 0.18, 0.20, 0.18, 0.9, BLUE, GOLD),
             (2.6, 0.68, 0.30, 0.22, 0.26, 0.1, GOLD, RED), (3.7, 0.64, 0.20, 0.30, 0.20, 0.6, GREEN_BOX, RED),
             (4.7, 0.60, 0.26, 0.18, 0.30, 0.3, SILVER, RED), (5.6, 0.70, 0.22, 0.24, 0.22, 1.1, RED, SILVER)]
    for g, (ang, dist, w, h, d, rot, body, rib) in enumerate(gifts):
        p, n, ribbon = box(rng, w, h, d, int(5000 * (w * h + w * d + h * d)))
        cr, sr = np.cos(rot), np.sin(rot)
        spin = np.array([[cr, 0, -sr], [0, 1, 0], [sr, 0, cr]])
        base = np.array([np.cos(ang) * dist, GROUND, np.sin(ang) * dist])
        q.add(p @ spin.T + base, n @ spin.T, np.where(ribbon[:, None], rib, body),
              np.where(ribbon, RIBBON, GIFT), T_GIFTS[0] + g * (T_GIFTS[1] - T_GIFTS[0]) / len(gifts),
              centre=base, pop=True)

    P = q.freeze(rng)
    P.sky = sky_layout(rng, cols or COLS, rows or ROWS)
    return P


def sky_layout(rng, cols, rows):
    n, f = cols * rows // 20, cols * rows // 60
    return {
        "stars": (rng.integers(0, rows, n), rng.integers(0, cols, n),
                  rng.choice(np.array([ord(c) for c in "..'.+*"]), n), rng.random(n) * TAU),
        "flakes": (rng.random(f) * rows, rng.random(f) * cols, rng.uniform(1.5, 4.0, f),
                   rng.random(f) * TAU, rng.random(f) < 0.35),
    }


def view(v, theta):
    c, s = np.cos(theta), np.sin(theta)
    x = v[:, 0] * c - v[:, 2] * s
    z = v[:, 0] * s + v[:, 2] * c
    ct, st = np.cos(TILT), np.sin(TILT)
    return np.stack([x, v[:, 1] * ct + z * st, z * ct - v[:, 1] * st], 1)


def project(v, theta, cols, rows, aspect):
    v = view(v, theta)
    f = CAM / (CAM + v[:, 2])
    return cols / 2 + v[:, 0] * f * SCALE * aspect, rows * HORIZON - v[:, 1] * f * SCALE, v[:, 2]


def put(char, col, emit, row, x, ch, tint, power, glow=0.6):
    rows, cols = char.shape
    if 0 <= row < rows and 0 <= x < cols:
        c = np.clip(np.asarray(tint) * power, 0, 1)
        char[row, x], col[row, x], emit[row, x] = ord(ch), c, c * glow


def star(char, col, emit, cx, cy, size, t, aspect, flash=0.0):
    # thin rays first, then a filled five-pointed star on top;
    # when it lights up it bursts white with long rays, then settles to gold
    tint = np.array(GOLD) + (1 - np.array(GOLD)) * flash
    power = 1 + 1.6 * flash
    for k in range(8):
        ang = k * TAU / 8 + 0.10 * np.sin(t * hz(0.7))
        if np.sin(ang) < -0.3:                                           # no rays down into the tree
            continue
        reach = size * (3.0 + 0.8 * np.sin(t * hz(3) + k * 1.3)) * (1.0 if k % 2 == 0 else 0.6) * (1 + flash)
        ch = "-/|\\"[int(round(np.degrees(ang) % 180 / 45)) % 4]
        for s in np.arange(size * 1.1, reach, 0.5):
            y, x = int(round(cy - np.sin(ang) * s)), int(round(cx + np.cos(ang) * s * aspect))
            put(char, col, emit, y, x, ch, tint, power * 0.6 * (1 - s / reach))
    R, r_in = size, size * 0.45
    spin = 0.15 * np.sin(t * hz(0.9))
    for y in range(int(cy - R) - 1, int(cy + R) + 2):
        for x in range(int(cx - R * aspect) - 1, int(cx + R * aspect) + 2):
            dx, dy = (x - cx) / aspect, y - cy
            r = np.hypot(dx, dy)
            a = (np.arctan2(dx, -dy) - spin) % (TAU / 5) / (TAU / 5)
            if r <= r_in + (R - r_in) * abs(a - 0.5) * 2:
                put(char, col, emit, y, x, "@" if r < R * 0.35 else ("#" if r < R * 0.65 else "*"),
                    tint, power * (1.15 - 0.3 * r / R), glow=0.9)


def sky(P, char, col, t, front):
    rows, cols = char.shape
    if not front:
        ys, xs, chs, ph = P.sky["stars"]
        b = 0.18 + 0.5 * np.sin(t * hz(1.3) + ph) ** 8
        char[ys, xs], col[ys, xs] = chs, (b[:, None] * np.array([0.8, 0.85, 1.0]))
    y0, x0, speed, ph, near = P.sky["flakes"]
    sel = near if front else ~near
    speed = speed * np.where(near, 1.6, 1.0)
    if LOOP:                                                         # whole screen-heights per loop
        speed = np.maximum(1, np.round(speed * LOOP / rows)) * rows / LOOP
    y = ((y0 + t * speed) % rows)[sel].astype(int)
    x = ((x0 + 1.5 * np.sin(t * hz(0.8) + ph)) % cols)[sel].astype(int)
    char[y, x] = np.where(near[sel], ord("*"), ord("."))
    col[y, x] = np.where(near[sel], 0.85, 0.5)[:, None]


def frame(P, t, cols, rows, aspect):
    char = np.zeros((rows, cols), np.int32)
    col = np.zeros((rows, cols, 3), np.float32)
    emit = np.zeros((rows, cols, 3), np.float32)
    theta = SPIN * t
    info = {"rotation": np.degrees(theta) % 360}

    sky(P, char, col, t, front=False)

    vis = t >= P.t0
    age = t - P.t0[vis]
    kind = P.kind[vis].copy()
    s = np.where(P.pop[vis], pop(age / 0.35), 1.0)
    pos = P.centre[vis] + (P.pos[vis] - P.centre[vis]) * s[:, None]

    # shading: diffuse from a light fixed to the camera, plus per-kind effects
    n = view(P.nrm[vis], theta)
    lam = np.clip(n @ LIGHT, 0, 1)
    b = (0.45 + 0.55 * lam) * P.gain[vis]
    rgb = P.col[vis] * b[:, None]
    glow = np.zeros_like(b)

    frost = (kind == NEEDLE) & (age < 0.25)                               # white growth front
    kind[frost], rgb[frost], b[frost] = SNOW, 0.95, 0.9

    bulb = kind == BULB
    tw = 0.5 + 0.5 * np.sin(t * hz(4) + P.phase[vis][bulb])
    b[bulb] = 0.35 + 0.65 * tw
    rgb[bulb] = P.col[vis][bulb] * (0.55 + 0.6 * tw)[:, None]
    glow[bulb] = 0.35 * tw

    tinsel = kind == GARLAND
    shimmer = 0.75 + 0.45 * np.sin(t * hz(6) + P.phase[vis][tinsel]) ** 2
    rgb[tinsel] *= shimmer[:, None]
    glow[tinsel] = 0.12

    ball = kind == BALL
    spec = lam[ball] ** 14
    rgb[ball] += spec[:, None] * (1 - rgb[ball])
    b[ball] += spec
    glow[ball] = 0.3 * spec

    level = np.clip((b + 0.12 * P.jitter[vis]) * LEVELS, 0, LEVELS - 1).astype(int)
    code = RAMP[kind, level]

    # z-buffer: write far to near so the nearest point owns each cell
    sx, sy, depth = project(pos, theta, cols, rows, aspect)
    ix, iy = np.floor(sx).astype(int), np.floor(sy).astype(int)
    ok = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
    order = np.argsort(-depth[ok], kind="stable")
    cell = (iy * cols + ix)[ok][order]
    rgb = np.clip(rgb, 0, 1)
    char.reshape(-1)[cell] = code[ok][order]
    col.reshape(-1, 3)[cell] = rgb[ok][order]
    emit.reshape(-1, 3)[cell] = (rgb * glow[:, None])[ok][order]
    info["lights"] = int(bulb.sum() // BULB_PTS)

    if t > T_STAR:
        on = float(smooth((t - T_STAR) / 0.3))
        flash = float(np.clip(1 - (t - T_STAR) / 1.0, 0, 1) ** 2)
        tx, ty, _ = project(np.array([[0, Y1 + 0.09, 0]]), theta, cols, rows, aspect)
        star(char, col, emit, tx[0], ty[0], (1.6 + 1.6 * on) * (1 + 0.05 * np.sin(t * hz(3))), t, aspect,
             flash=flash)

    sky(P, char, col, t, front=True)

    if t > T_MSG:
        row, x0 = rows - 3, (cols - len(MESSAGE)) // 2
        shown = min(len(MESSAGE), int((t - T_MSG) * 10))
        char[row - 1:row + 2, max(x0 - 3, 0):x0 + shown + 3] = 0          # clear a band
        for i, ch in enumerate(MESSAGE[:shown]):
            if ch != " ":
                tint = (RED, GOLD, GREEN_BOX)[(i // 2 + int(t * 1.5)) % 3]
                put(char, col, emit, row, x0 + i, ch, tint, 0.85 + 0.25 * np.sin(t * hz(5) + i))
    info["letters"] = int((char > 0).sum())
    return char, col, emit, info


# window
TITLE = "ASCII Christmas Tree"
CW, CH, FONT_PX = 9, 15, 14
COLS, ROWS = 88, 74
W, H = COLS * CW, ROWS * CH
MONO = "menlo,consolas,dejavusansmono,couriernew,monospace"
HINT = "Space pause · R restart · S screenshot · Esc quit"
BG = np.array([6, 8, 14], np.float32) / 255
DIM, ACCENT = (96, 104, 122), (255, 196, 90)


class Renderer:
    def __init__(self, cols=COLS, rows=ROWS, cw=CW, ch=CH, font_px=FONT_PX, hud_px=14, hud_h=64,
                 fullscreen=False):
        pygame.init()
        self.cols, self.rows, self.cw, self.ch = cols, rows, cw, ch
        self.w, self.h = cols * cw, rows * ch
        self.hud_h = hud_h
        if fullscreen:
            size = (self.w, self.h)
            self.screen = pygame.display.set_mode(size, pygame.FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode((self.w, self.h + hud_h))
        pygame.display.set_caption(TITLE)
        font = pygame.font.SysFont(MONO, font_px)
        atlas = []
        for code in range(32, 127):
            s = pygame.Surface((cw, ch))
            g = font.render(chr(code), True, (255, 255, 255))
            s.blit(g, ((cw - g.get_width()) // 2, (ch - g.get_height()) // 2))
            atlas.append(pygame.surfarray.array3d(s).transpose(1, 0, 2)[..., 0])
        self.atlas = np.stack(atlas).astype(np.float32) / 255                # glyph, CH, CW
        self.hud = pygame.font.SysFont(MONO, hud_px)
        self.art = pygame.Surface((self.w, self.h))

    def draw(self, char, col, emit, info, t, paused=False):
        g = self.atlas[np.clip(char - 32, 0, 94)]                            # rows, cols, CH, CW
        img = g[..., None] * col[:, :, None, None, :]
        img = img.transpose(0, 2, 1, 3, 4).reshape(self.h, self.w, 3) + BG
        pygame.surfarray.blit_array(self.art, (np.clip(img, 0, 1) * 255).astype(np.uint8).transpose(1, 0, 2))

        # bloom: blur the emissive grid, upscale smoothly and add it on top
        e = emit
        for _ in range(2):
            p = np.pad(e, ((1, 1), (1, 1), (0, 0)), mode="edge")
            e = sum(p[dy:dy + self.rows, dx:dx + self.cols] for dy in range(3) for dx in range(3)) / 9
        small = pygame.surfarray.make_surface((np.clip(e * 1.3, 0, 1) * 255).astype(np.uint8).transpose(1, 0, 2))
        self.art.blit(pygame.transform.smoothscale(small, (self.w, self.h)), (0, 0),
                      special_flags=pygame.BLEND_RGB_ADD)

        self.screen.fill(tuple(int(c * 255) for c in BG))
        self.screen.blit(self.art, (0, 0))
        if not self.hud_h:
            return
        y = self.h + 8
        left = f"rotation {info['rotation']:6.2f}°    lights {info['lights']:3d}"
        self.screen.blit(self.hud.render(left, True, DIM), (16, y))
        self.screen.blit(self.hud.render(f"letters {info['letters']:,}", True, DIM), (16, y + 20))
        status = "paused" if paused else f"t {t:05.2f}s"
        s = self.hud.render(status, True, ACCENT)
        self.screen.blit(s, (self.w - s.get_width() - 16, y))
        s = self.hud.render(HINT, True, DIM)
        self.screen.blit(s, (self.w - s.get_width() - 16, y + 20))


LIVE_START = 14.0


def run_live(P, fps, grow=False, fullscreen=False, cols=COLS, rows=ROWS, cw=CW, ch=CH,
             font_px=FONT_PX):
    r = Renderer(cols, rows, cw, ch, font_px, hud_h=0, fullscreen=fullscreen)
    clock = pygame.time.Clock()
    t, paused = (0.0 if grow else LIVE_START), False
    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                return
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_r:
                    t = 0.0 if grow else LIVE_START
                elif ev.key == pygame.K_s:
                    pygame.image.save(r.screen, f"christmas_tree_{t:05.2f}.png")
        dt = clock.tick(fps) / 1000
        if not paused:
            t += dt
        r.draw(*frame(P, t, cols, rows, ch / cw), t, paused)
        pygame.display.flip()


def record(P, path, seconds, fps, grid=(COLS, ROWS, CW, CH, FONT_PX), hud_h=64, start=0.0, crf=18):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("ffmpeg not found on PATH")
    cols, rows, cw, ch, font_px = grid
    r = Renderer(cols, rows, cw, ch, font_px, hud_h=hud_h)
    w, h = r.screen.get_size()
    proc = subprocess.Popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
                             "-movflags", "+faststart", path],
                            stdin=subprocess.PIPE)
    frames = int(round(seconds * fps))
    for i in range(frames):
        t = start + i / fps
        r.draw(*frame(P, t, cols, rows, ch / cw), t)
        proc.stdin.write(pygame.image.tobytes(r.screen, "RGB"))
        if i % fps == 0:
            print(f"\r{i}/{frames} frames", end="", flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"\rwrote {path}            ")


# 4K wallpaper: 192 x 72 cells of 20 x 30 px = 3840 x 2160, finished tree, seamless loop
WALL_GRID = (192, 72, 20, 30, 28)
WALL_LOOP = 40.0                     # two full turns
WALL_START = 20.0                    # skip the build-up; a whole turn so the loop starts facing front


def main():
    global LOOP
    ap = argparse.ArgumentParser(description=TITLE)
    ap.add_argument("--record", metavar="OUT.mp4", help="render headless to a video file")
    ap.add_argument("--wallpaper", action="store_true", help="with --record: 4K seamless loop, no HUD")
    ap.add_argument("--4k", dest="uhd", action="store_true", help="with --record: 4K from the start, no HUD")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--complete", action="store_true", help="live mode: start with the finished tree")
    ap.add_argument("--fullscreen", action="store_true", help="live mode: use fullscreen")
    args = ap.parse_args()
    if args.wallpaper:
        if not args.record:
            sys.exit("--wallpaper needs --record OUT.mp4")
        LOOP = WALL_LOOP
        cols, rows = WALL_GRID[:2]
        record(build(cols, rows), args.record, args.seconds or LOOP, args.fps, grid=WALL_GRID, hud_h=0,
               start=WALL_START, crf=16)
    elif args.uhd:
        if not args.record:
            sys.exit("--4k needs --record OUT.mp4")
        cols, rows = WALL_GRID[:2]
        record(build(cols, rows), args.record, args.seconds or 20.0, args.fps, grid=WALL_GRID, hud_h=0, crf=16)
    elif args.record:
        record(build(), args.record, args.seconds or 20.0, args.fps)
    else:
        fullscreen = args.fullscreen
        if fullscreen:
            pygame.init()
            info = pygame.display.Info()
            cw, ch, font_px = 10, 15, 28
            cols, rows = info.current_w // cw, info.current_h // ch
            if cols < 100:
                cols = 100
            if rows < 50:
                rows = 50
            P = build(cols, rows)
        else:
            cw, ch, font_px = 10, 12, 18
            cols, rows = 100, 60
            P = build(cols, rows)
        run_live(P, args.fps, grow=not args.complete, fullscreen=fullscreen, cols=cols, rows=rows,
                 cw=cw, ch=ch, font_px=font_px)


if __name__ == "__main__":
    main()
