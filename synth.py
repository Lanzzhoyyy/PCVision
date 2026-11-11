"""Synthetic stand-in images for PC components.

WHY THIS EXISTS: the build environment had no internet, so real product photos
could not be downloaded. These are crude drawings (CPU, motherboard, RAM stick,
GPU) with randomised colours, layout, rotation, background, noise and an
optional "photographed from a phone screen" effect (bezel, moire, glare,
perspective, blur, JPEG artefacts).

They let the whole pipeline run end to end. Accuracy measured on them is NOT a
valid result for your report. Put real photos in data/images/<category>/ and
use data/real_test/<category>/ for the held-out test set (see README).
"""
import cv2
import numpy as np

W, H = 320, 240
CATS = ("cpu", "motherboard", "ram", "gpu")


def _rgb(rng, lo=0, hi=256):
    return tuple(int(v) for v in rng.integers(lo, hi, 3))


# ---------------------------------------------------------------- backgrounds
def _background(rng, hard=False):
    kind = int(rng.integers(0, 4))
    if kind == 0:
        bg = np.full((H, W, 3), int(rng.integers(200, 256)), np.uint8)       # white product shot
    elif kind == 1:
        bg = np.full((H, W, 3), _rgb(rng, 30, 200), np.uint8)                # flat desk colour
    elif kind == 2:
        a, b = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
        t = np.linspace(0, 1, W)[None, :, None]
        bg = (a * (1 - t) + b * t).astype(np.uint8)
        bg = np.tile(bg, (H, 1, 1))
    else:
        bg = np.clip(rng.normal(rng.integers(60, 180), 18, (H, W, 3)), 0, 255).astype(np.uint8)
    if hard:                                                                  # clutter
        for _ in range(int(rng.integers(4, 10))):
            p1 = (int(rng.integers(0, W)), int(rng.integers(0, H)))
            p2 = (p1[0] + int(rng.integers(10, 80)), p1[1] + int(rng.integers(10, 60)))
            cv2.rectangle(bg, p1, p2, _rgb(rng), -1)
    return bg


# ----------------------------------------------------------------- components
def _draw_cpu(rng):
    s = int(rng.integers(100, 150))
    comp = np.zeros((s, s, 3), np.uint8)
    mask = np.zeros((s, s), np.uint8)
    cv2.rectangle(mask, (0, 0), (s - 1, s - 1), 255, -1)
    sub = [(40, 120, 60), (120, 160, 190), (30, 90, 40), (90, 110, 130)][int(rng.integers(0, 4))]
    comp[:] = sub
    if rng.random() < 0.5:   # top view: metal heat spreader
        m = int(s * rng.uniform(0.12, 0.2))
        g = int(rng.integers(165, 220))
        cv2.rectangle(comp, (m, m), (s - m, s - m), (g, g, g), -1)
        cv2.rectangle(comp, (m, m), (s - m, s - m), (g - 50,) * 3, 2)
        for i in range(int(rng.integers(2, 5))):
            y = m + 12 + i * 11
            cv2.putText(comp, rng.choice(["CORE", "RYZEN", "INTEL", "i5", "AMD"]), (m + 8, y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (g - 90,) * 3, 1)
        cv2.circle(comp, (m // 2, m // 2), 3, (200, 200, 200), -1)
    else:                    # bottom view: grid of gold contacts or pins
        gold = (50, 180, 220)
        step = int(rng.integers(6, 10))
        for y in range(8, s - 8, step):
            for x in range(8, s - 8, step):
                if abs(x - s / 2) < s * 0.18 and abs(y - s / 2) < s * 0.18:
                    continue
                cv2.circle(comp, (x, y), 2, gold, -1)
        cv2.fillConvexPoly(comp, np.array([[2, 2], [14, 2], [2, 14]]), (220, 220, 220))
    return comp, mask


def _draw_mobo(rng):
    w, h = int(rng.integers(200, 290)), int(rng.integers(170, 225))
    pcb = [(25, 25, 25), (40, 90, 30), (60, 40, 20), (210, 210, 210), (45, 45, 45)][int(rng.integers(0, 5))]
    comp = np.full((h, w, 3), pcb, np.uint8)
    mask = np.full((h, w), 255, np.uint8)
    light = int(np.mean(pcb)) > 128
    ink = (60, 60, 60) if light else (200, 200, 200)
    ss = int(0.2 * min(w, h))                                            # CPU socket
    cv2.rectangle(comp, (int(0.25 * w), int(0.2 * h)), (int(0.25 * w) + ss, int(0.2 * h) + ss), (170, 170, 170), -1)
    cv2.rectangle(comp, (int(0.25 * w), int(0.2 * h)), (int(0.25 * w) + ss, int(0.2 * h) + ss), (90, 90, 90), 2)
    slot_col = [(20, 20, 20), (235, 235, 235), (90, 90, 90)][int(rng.integers(0, 3))]
    for i in range(int(rng.choice([2, 4]))):                              # DIMM slots
        x = int(0.62 * w) + i * int(0.05 * w)
        cv2.rectangle(comp, (x, int(0.08 * h)), (x + 6, int(0.5 * h)), slot_col, -1)
    for i in range(int(rng.integers(2, 4))):                              # PCIe slots
        y = int(0.58 * h) + i * int(0.13 * h)
        cv2.rectangle(comp, (int(0.08 * w), y), (int(0.08 * w) + int(rng.integers(120, 190)), y + 7), slot_col, -1)
    cv2.rectangle(comp, (int(0.05 * w), int(0.05 * h)), (int(0.2 * w), int(0.18 * h)), (110, 110, 110), -1)   # VRM sink
    cv2.rectangle(comp, (int(0.15 * w), int(0.02 * h)), (int(0.45 * w), int(0.09 * h)), (110, 110, 110), -1)
    cv2.rectangle(comp, (int(0.68 * w), int(0.66 * h)), (int(0.68 * w) + 28, int(0.66 * h) + 28), (130, 130, 130), -1)  # chipset
    for _ in range(int(rng.integers(10, 25))):                            # capacitors / pads
        cv2.circle(comp, (int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10))), int(rng.integers(2, 5)), ink, -1)
    for i in range(int(rng.integers(4, 8))):                              # I/O ports on left edge
        cv2.rectangle(comp, (0, 6 + i * int(0.11 * h)), (int(0.07 * w), 6 + i * int(0.11 * h) + 12),
                      _rgb(rng, 80, 256), -1)
    return comp, mask


def _draw_ram(rng):
    w, h = int(rng.integers(250, 300)), int(rng.integers(40, 65))
    comp = np.zeros((h, w, 3), np.uint8)
    mask = np.full((h, w), 255, np.uint8)
    if rng.random() < 0.45:                                               # bare PCB with chips
        comp[:] = [(40, 90, 30), (25, 25, 25), (60, 40, 20)][int(rng.integers(0, 3))]
        n = int(rng.choice([4, 8]))
        cw = int((w - 30) / n)
        for i in range(n):
            cv2.rectangle(comp, (12 + i * cw, 8), (12 + i * cw + cw - 6, int(h * 0.62)), (20, 20, 20), -1)
    else:                                                                 # heat spreader
        c = _rgb(rng, 20, 230)
        comp[:] = c
        cv2.rectangle(comp, (0, 0), (w, 5), tuple(min(255, v + 60) for v in c), -1)
        cv2.putText(comp, rng.choice(["VENGEANCE", "FURY", "TRIDENT", "RIPJAWS", "CRUCIAL"]), (14, int(h * 0.45)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
    cv2.rectangle(comp, (0, int(h * 0.86)), (w, h), (50, 180, 220), -1)   # gold edge connector
    for x in range(2, w, 4):
        cv2.line(comp, (x, int(h * 0.86)), (x, h), (30, 130, 170), 1)
    nx = int(w * rng.uniform(0.4, 0.6))                                   # key notch
    cv2.rectangle(mask, (nx, int(h * 0.9)), (nx + 5, h), 0, -1)
    return comp, mask


def _draw_gpu(rng):
    w, h = int(rng.integers(240, 300)), int(rng.integers(85, 125))
    fing = 14
    comp = np.zeros((h + fing, w, 3), np.uint8)
    mask = np.zeros((h + fing, w), np.uint8)
    body = [(35, 35, 35), (60, 60, 60), (200, 200, 200), (30, 30, 120)][int(rng.integers(0, 4))]
    cv2.rectangle(comp, (10, 0), (w - 1, h - 1), body, -1)
    cv2.rectangle(mask, (10, 0), (w - 1, h - 1), 255, -1)
    cv2.rectangle(comp, (0, 0), (10, h - 1), (170, 170, 175), -1)         # I/O bracket
    cv2.rectangle(mask, (0, 0), (10, h - 1), 255, -1)
    for i in range(3):
        cv2.rectangle(comp, (2, 10 + i * 22), (8, 22 + i * 22), (20, 20, 20), -1)
    n = int(rng.choice([2, 3]))
    r = int(min(h * 0.42, (w - 40) / (n * 2.2)))
    for i in range(n):
        cx = 25 + int((i + 0.5) * (w - 40) / n)
        cy = h // 2
        cv2.circle(comp, (cx, cy), r, (15, 15, 15), -1)
        cv2.circle(comp, (cx, cy), r, (140, 140, 140), 2)
        a0 = rng.uniform(0, 6.28)
        for k in range(7):
            a = a0 + k * 6.28 / 7
            cv2.line(comp, (cx, cy), (cx + int(r * 0.9 * np.cos(a)), cy + int(r * 0.9 * np.sin(a))), (90, 90, 90), 3)
        cv2.circle(comp, (cx, cy), max(3, r // 5), (200, 200, 200), -1)
    cv2.rectangle(comp, (10, h - 8), (w - 1, h - 3), _rgb(rng, 100, 256), -1)   # accent strip
    cv2.rectangle(comp, (12, h), (int(w * 0.45), h + fing - 1), (50, 180, 220), -1)  # PCIe gold fingers
    cv2.rectangle(mask, (12, h), (int(w * 0.45), h + fing - 1), 255, -1)
    return comp, mask


_DRAW = {"cpu": _draw_cpu, "motherboard": _draw_mobo, "ram": _draw_ram, "gpu": _draw_gpu}


def _paste(bg, comp, mask, rng, max_angle):
    ch, cw = comp.shape[:2]
    ang = rng.uniform(-max_angle, max_angle)
    M = cv2.getRotationMatrix2D((cw / 2, ch / 2), ang, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(ch * sin + cw * cos), int(ch * cos + cw * sin)
    M[0, 2] += nw / 2 - cw / 2
    M[1, 2] += nh / 2 - ch / 2
    comp_r = cv2.warpAffine(comp, M, (nw, nh))
    mask_r = cv2.warpAffine(mask, M, (nw, nh))
    scale = min(1.0, (W * 0.94) / nw, (H * 0.94) / nh) * rng.uniform(0.8, 1.0)
    nw2, nh2 = max(8, int(nw * scale)), max(8, int(nh * scale))
    comp_r = cv2.resize(comp_r, (nw2, nh2), interpolation=cv2.INTER_AREA)
    mask_r = cv2.resize(mask_r, (nw2, nh2), interpolation=cv2.INTER_AREA)
    x = int(rng.integers(0, W - nw2 + 1))
    y = int(rng.integers(0, H - nh2 + 1))
    roi = bg[y:y + nh2, x:x + nw2]
    roi[:] = np.where((mask_r > 127)[..., None], comp_r, roi)
    return bg


# -------------------------------------------------------- capture simulation
def phone_screen(img, rng, strength=1.0):
    """Simulate photographing a phone screen with a laptop webcam."""
    out = img.astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    a = rng.uniform(0, np.pi)
    f = rng.uniform(0.5, 1.4)
    out *= (1 + 0.07 * strength * np.sin((xx * np.cos(a) + yy * np.sin(a)) * f))[..., None]   # moire
    gx, gy = rng.uniform(0, W), rng.uniform(0, H)
    glare = np.exp(-(((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * (rng.uniform(25, 60)) ** 2)))
    out += (45 * strength * glare)[..., None]                                                   # glare
    out = np.clip(out, 0, 255).astype(np.uint8)
    bz = int(rng.integers(6, 22))                                                               # phone bezel
    inner = cv2.resize(out, (W - 2 * bz, H - 2 * bz))
    framed = np.zeros_like(out)
    framed[bz:H - bz, bz:W - bz] = inner
    j = 12 * strength                                                                           # perspective
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = src + rng.uniform(-j, j, src.shape).astype(np.float32)
    framed = cv2.warpPerspective(framed, cv2.getPerspectiveTransform(src, dst), (W, H),
                                 borderMode=cv2.BORDER_REPLICATE)
    return framed


def degrade(img, rng, strength=1.0):
    """Webcam-like noise, blur, brightness/contrast and JPEG artefacts."""
    k = int(rng.choice([1, 3, 3, 5])) if strength > 0 else 1
    out = cv2.GaussianBlur(img, (k, k), 0) if k > 1 else img.copy()
    out = out.astype(np.float32) * rng.uniform(0.75, 1.2) + rng.uniform(-20, 20)
    out += rng.normal(0, 4 * strength, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 90))])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def blur_unclear(img):
    """Make an image 'unclear' (heavily out of focus) for the rejection test."""
    return cv2.GaussianBlur(img, (0, 0), 9)


def generate(category, rng, screen=False, hard=False):
    bg = _background(rng, hard)
    comp, mask = _DRAW[category](rng)
    img = _paste(bg, comp, mask, rng, max_angle=28 if hard else 10)
    if hard:
        for _ in range(int(rng.integers(1, 3))):                       # partial occlusion
            x, y = int(rng.integers(0, W - 40)), int(rng.integers(0, H - 30))
            cv2.rectangle(img, (x, y), (x + int(rng.integers(20, 60)), y + int(rng.integers(15, 45))), _rgb(rng), -1)
    if screen:
        img = phone_screen(img, rng, 1.5 if hard else 1.0)
    return degrade(img, rng, 1.5 if hard else 1.0)


def make_dataset(per_class, seed, screen_frac=0.5, hard_frac=0.25):
    rng = np.random.default_rng(seed)
    imgs, labels = [], []
    for c in CATS:
        for _ in range(per_class):
            imgs.append(generate(c, rng, screen=rng.random() < screen_frac, hard=rng.random() < hard_frac))
            labels.append(c)
    return imgs, labels
