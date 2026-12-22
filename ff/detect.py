"""Find your kills from the team icon at the bottom middle of the screen.

CS2 deals a skull card above your icon for every kill. As it does, a beam of light
shoots up and the icon's ring flashes white. The icon is gold as T, blue as CT.
"""
import base64, hashlib, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from .common import prefer_hw_decode, DATA, tool, popen, probe, read_audio, read_exact
from . import killtype

VERSION = 8           # 8: each kill also carries its sound measurements (shots)
SCAN_THREADS = 4
FPS = 10               # the thresholds below are in frames at this rate
W, H, TOP = 200, 180, 880       # area looked at, in a 1080p frame, centred horizontally
CX, CY = 100, 148               # centre of the icon inside that area

def _mask(data):
    bits = np.unpackbits(np.frombuffer(base64.b64decode(data), np.uint8))
    return bits.reshape(40, 40) * np.uint8(255)

# shape of your own team's icon; a spectated player shows an avatar there instead
ICONS = [_mask("AAA4AAAAADgAAAAAOAAAAAB8AAAAAHwAAAAAfAAAAAD+AAAB////AAD///4AAD//+AAAH//wAAAH/+AAAAP/gAAAA/+AAAAH/4AAAAf/wAAAB//AAAAPx8AAgA+D4AHADgDgA+AMAGAP+AAAEB/8AAAAP/8AAAD/f4AAAf4/4AAH/A/wAQ/wB/mBH+AD/wH/wAH/AP8AAB+B+AAAD+fwAAAf//AAADP/mAAAAP8AAAAA/wAAAAH/gAAAB//AAAAP7+AAAD/D/AA="),   # T
         _mask("AZgAEYAFkAAZ4AfwAA/gD3AADuAuYAAGdD1ggQa8PcDDA7x9wMMDvHHAwwOO8YDnAY/3gOcB7/eA5wHv1wDnAOvHAOcA498A5wD73wD/APseAP8AeG4AfgB2fgB+AH6+AP8AfZ4R24h5fjuD/H5+P4H4fr4fJPh93h5keHvHPFp44x/85z/4v/nnn/3f8+eP8/Bjx84P/ufD539+z8PzfB3PgfO4BZ+B+aABvwDtgAGuAGWAAyAABYADIAAEwANgAATAA0AABMA=")]   # CT

def _grid():
    yy, xx = np.mgrid[:H, :W]
    r = np.hypot(xx - 99.5, yy - CY)
    ring = (r > 29) & (r < 33.5) & (np.abs(yy - CY) > 4)
    d = np.hypot(*(np.mgrid[:40, :40] - 19.5)) < 25
    return ring, d

RING, DISK = _grid()
SIDES = np.r_[20:55, 145:180]   # background level with the icon, for comparison
# the beam leans further right with every card, so sample along several slants
_ROWS = np.arange(30, 80)[:, None]
_SLANTS = [np.clip(np.round(CX + np.arange(-40, 41)[None, :] + s * (CY - _ROWS)).astype(int), 0, W - 1)
           for s in np.arange(0, 0.51, 0.05)]

def _beam(gray):
    """How much a narrow column above the card stands out from both of its sides."""
    best = 0.0
    for cols in _SLANTS:
        p = np.median(gray[_ROWS, cols], axis=0)
        best = max(best, np.median(p[30:51]) - max(np.median(p[8:18]), np.median(p[63:73])))
    return float(best)

def features(img):
    """-> [icon match, icon backing, backing around it, ring whiteness, white around it, beam]"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    window = gray[CY - 23:CY + 23, CX - 23:CX + 23]
    found = []
    for icon in ICONS:
        _, v, _, loc = cv2.minMaxLoc(cv2.matchTemplate(window, icon, cv2.TM_CCOEFF_NORMED))
        found.append((v, loc, icon))
    match, (x, y), icon = max(found, key=lambda f: f[0])
    disc = window[y:y + 40, x:x + 40]
    backing = np.median(disc[(icon == 0) & DISK])
    around = np.median(gray[156:174, np.r_[20:60, 140:180]])
    ring = np.percentile(img[RING].min(axis=1), 60)
    white = np.median(img[156:174, SIDES].min(axis=2))
    beam = _beam(gray.astype(np.float32)) if match > 0.35 else 0.0
    return [match, float(backing), float(around), float(ring), float(white), beam]

def find_kills(feats):
    """Frame numbers at which a new kill card is dealt."""
    f = np.asarray(feats, np.float32).reshape(-1, 6)
    match, backing, around, ring, white, beam = f.T
    lift, ring_lift = backing - around, ring - white
    kills = []

    # 1. a beam that lasts, starting as the icon lights up (kills 1-5 of a round)
    on = (beam > 35) & (match > 0.35)
    n = 0
    while n < len(f):
        if not on[n]:
            n += 1
            continue
        m = n
        while m + 1 < len(f) and on[m + 1:m + 3].any():
            m += 1
        if n and (m - n >= 3 or m == len(f) - 1) \
                and lift[max(0, n - 3):n + 3].max() - np.median(lift[max(0, n - 12):max(1, n - 2)]) > 30:
            hits = [n]
            for j in range(n + 4, m - 5):   # lights up again mid-beam = another kill
                if lift[j] - lift[j - 2:j].min() > 45 and backing[j] - backing[j - 2:j].min() > 45 \
                        and j - hits[-1] > 3:
                    hits.append(j)
            kills += hits
        n = m + 1

    # 2. the ring turning white and the icon changing with it (also covers kills with no beam)
    for n in range(6, len(f) - 2):
        if match[n:n + 3].min() > 0.6 and ring[n:n + 3].min() > 150 \
                and ring_lift[n:n + 3].min() - np.median(ring_lift[n - 6:n - 1]) > 45 \
                and np.median(match[n - 6:n - 1]) - np.median(match[n:n + 3]) > 0.04 \
                and all(abs(n - k) > 8 for k in kills):
            kills.append(n)
    return sorted(kills)

def _frames(path, info, fps, start=0.0, dur=None, hw=True):
    # Work at an effective 1080p so the icon is the same size for every recording.
    sw = int(round(info["w"] * 1080 / info["h"] / 2)) * 2
    a = [tool("ffmpeg"), "-v", "error"]
    if hw:
        a += ["-hwaccel", "auto"]
    if start > 0:
        a += ["-ss", f"{start:.4f}"]
    a += ["-i", str(path)]
    if dur is not None:
        a += ["-t", f"{dur:.4f}"]
    a += ["-an", "-vf", f"fps={fps},scale={sw}:1080,crop={W}:{H}:{(sw - W) // 2}:{TOP}",
          "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    p = popen(a, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    i = 0
    try:
        while True:
            b = read_exact(p.stdout, W * H * 3)
            if b is None:
                break
            yield start + i / fps, np.frombuffer(b, np.uint8).reshape(H, W, 3)
            i += 1
    finally:
        p.kill()
        p.wait()

def _refine(path, info, t):
    """Pin down the first frame the kill shows (to ~1/30 s)."""
    start = max(0.0, t - 0.2)
    before = None
    for ft, img in _frames(path, info, 30, start, t - start + 0.15, hw=False):
        f = features(img)
        if before is None:
            before = f
        elif before[0] - f[0] > 0.04 or (f[5] > 35 and before[5] <= 35):
            return ft
    return t

def _thumbnail(path, info, t, png):
    """Picture of the card once its flash has faded."""
    for at in (t + 0.9, t):
        for _, img in _frames(path, info, 30, at, 0.1, hw=False):
            cv2.imencode(".png", img[70:H, 55:145])[1].tofile(png)
            return

def _snap_to_shot(path, t, track):
    """Move the kill time onto the loudest sharp transient just before the UI update."""
    sr = 24000
    start = max(0.0, t - 0.25)
    a = read_audio(path, sr, 1, start, 0.3, track)[:, 0]
    hop = 240
    if len(a) < hop * 8:
        return t
    d = np.diff(a, prepend=a[0])
    e = np.sqrt((d[:len(d) // hop * hop].reshape(-1, hop) ** 2).mean(axis=1))
    rise = np.maximum(np.diff(e, prepend=e[0]), 0)
    i = int(rise.argmax())
    if rise[i] < 3 * (np.median(rise) + 1e-5):
        return t
    return start + i * hop / sr

def _key(path, cfg):
    st = os.stat(path)
    s = json.dumps([VERSION, str(path), st.st_size, st.st_mtime, cfg["audio_track"]])
    return hashlib.sha1(s.encode()).hexdigest()

def scan(path, cfg, progress=lambda f: None, cancel=lambda: False):
    """-> list of {"t": seconds, "png": thumbnail of the kill card}"""
    cache = DATA / "scans" / (_key(path, cfg) + ".json")
    thumbs = DATA / "scans" / cache.stem
    if cache.exists():
        kills = json.loads(cache.read_text())
        if all(os.path.exists(k["png"]) for k in kills):
            progress(1.0)
            return kills
    thumbs.mkdir(parents=True, exist_ok=True)
    info = probe(path)

    dur = info["duration"]
    parts = SCAN_THREADS if dur > 60 else 1
    span = int(dur * FPS / parts) / FPS if parts > 1 else None
    seen = [0] * parts

    def chunk(i, hw):
        """Decode one slice of the clip; keep only the measurements."""
        out = []
        start = i * span if span else 0.0
        length = span if span and i < parts - 1 else None
        for t, img in _frames(path, info, FPS, start, length, hw=hw):
            if cancel():
                raise InterruptedError
            out.append((t, features(img)))
            seen[i] += 1
            if i == 0 and len(out) % 20 == 0 and dur:
                progress(min(0.95, sum(seen) / (dur * FPS)))
        if not out and hw:   # hardware decode failed
            return chunk(i, False)
        return out

    with ThreadPoolExecutor(parts) as ex:
        chunks = list(ex.map(lambda i: chunk(i, prefer_hw_decode(info)), range(parts)))
    if not all(chunks[:1]):
        raise ValueError("FFmpeg could not decode this clip")

    frames = [fr for c in chunks for fr in c]
    def finish(i, n):
        """Thumbnail + exact timing for one kill (independent of the others)."""
        if cancel():
            raise InterruptedError
        t = frames[n][0]
        png = str(thumbs / f"{i}.png")
        _thumbnail(path, info, t, png)
        kt = round(_snap_to_shot(path, _refine(path, info, t), cfg["audio_track"]), 3)
        return {"t": kt, "png": png, **killtype.measure(path, kt, cfg["audio_track"])}

    found = find_kills([f for _, f in frames])
    with ThreadPoolExecutor(max(1, min(SCAN_THREADS, len(found)))) as ex:
        kills = list(ex.map(lambda a: finish(*a), enumerate(found)))
    cache.write_text(json.dumps(kills))
    progress(1.0)
    return kills

def moments(path, kills, gap=4.5):
    """Group kills that happen close together into one multi-kill moment."""
    out = []
    for k in sorted(kills, key=lambda k: k["t"]):
        if out and k["t"] - out[-1]["kills"][-1]["t"] <= gap and len(out[-1]["kills"]) < 5:
            out[-1]["kills"].append(k)
        else:
            out.append({"path": str(path), "kills": [k], "star": False, "on": True})
    return out

def score(m):
    n = len(m["kills"])
    span = m["kills"][-1]["t"] - m["kills"][0]["t"]
    return n * 10 + (n - 1) * 4 / (1 + span) + (1000 if m["star"] else 0)
