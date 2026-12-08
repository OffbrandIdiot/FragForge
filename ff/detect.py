"""Find your kills by looking for the hollow red box in the killfeed."""
import hashlib, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from .common import DATA, tool, popen, probe, read_audio, read_exact

VERSION = 6
SCAN_THREADS = 4

def _roi_pixels(info, roi):
    # Work at an effective 1080p so box sizes are the same for every recording.
    sh = 1080
    sw = int(round(info["w"] * sh / info["h"] / 2)) * 2
    x, y, w, h = roi
    cw, ch = int(sw * w) // 2 * 2, int(sh * h) // 2 * 2
    cx, cy = min(int(sw * x), sw - cw), min(int(sh * y), sh - ch)
    return sw, sh, cx, cy, cw, ch

def _frames(path, info, roi, fps, start=0.0, dur=None, hw=True):
    sw, sh, cx, cy, cw, ch = _roi_pixels(info, roi)
    a = [tool("ffmpeg"), "-v", "error"]
    if hw:
        a += ["-hwaccel", "auto"]
    if start > 0:
        a += ["-ss", f"{start:.4f}"]
    a += ["-i", str(path)]
    if dur is not None:
        a += ["-t", f"{dur:.4f}"]
    a += ["-an", "-vf", f"fps={fps},scale={sw}:{sh},crop={cw}:{ch}:{cx}:{cy}",
          "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    p = popen(a, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    i = 0
    try:
        while True:
            b = read_exact(p.stdout, cw * ch * 3)
            if b is None:
                break
            yield start + i / fps, np.frombuffer(b, np.uint8).reshape(ch, cw, 3)
            i += 1
    finally:
        p.kill()
        p.wait()

def red_mask(img, color, tol):
    r, g, b = color
    target = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0].astype(np.int16)
    dh = np.abs(h - int(target[0]))
    dh = np.minimum(dh, 180 - dh)
    ok = (dh <= 3 + tol // 10) & (hsv[..., 1] >= max(60, int(target[1]) - tol * 2)) \
         & (hsv[..., 2] >= max(50, int(target[2]) - tol * 2))
    return ok.astype(np.uint8) * 255

def find_boxes(img, color, tol):
    """Wide, short rectangles with a red border and a mostly non-red middle."""
    mask = red_mask(img, color, tol)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if not (18 <= h <= 48 and w >= 90 and w >= 3 * h):
            continue
        m = closed[y:y + h, x:x + w] > 0
        top = m[:4].any(axis=0).mean()
        bot = m[-4:].any(axis=0).mean()
        left = m[:, :4].any(axis=1).mean()
        right = m[:, -4:].any(axis=1).mean()
        inner = m[5:-5, 5:-5].mean()
        # a filled red box is a death entry or scenery, not your kill
        if min(top, bot) > 0.8 and min(left, right) > 0.6 and inner < 0.3:
            out.append((x, y, w, h))
    return sorted(out, key=lambda b: b[1])

def _signature(img, box):
    """The bright text/icons inside the entry, which survive fades and background changes."""
    x, y, w, h = box
    g = cv2.cvtColor(img[y + 5:y + h - 5, x + 5:x + w - 5], cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (240, 20), interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.GaussianBlur(np.clip((g - 60) * 2, 0, 255), (3, 3), 0.8), w

def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))

def _same(a, b):
    # compare in thirds: your name and gun repeat, so every part has to match
    (a, wa), (b, wb) = a, b
    if abs(wa - wb) > 10:
        return False
    for k in range(0, 240, 80):
        pa, pb = a[1:-1, k + 2:k + 78], b[:, k:k + 80]
        if max(_corr(pa, pb[1 + dy:19 + dy, 2 + dx:78 + dx])
               for dy in (-1, 0, 1) for dx in (-2, -1, 0, 1, 2)) < 0.65:
            return False
    return True

def _refine(path, info, cfg, t, sig, y):
    """Pin down the first frame the entry is visible (to ~1/30 s)."""
    step = 1.0 / cfg["scan_fps"]
    start = max(0.0, t - step - 0.1)
    for ft, img in _frames(path, info, cfg["roi"], 30, start, t - start + step + 0.1, hw=False):
        if any(abs(b[1] - y) <= 6 and _same(sig, _signature(img, b)) for b in find_boxes(img, cfg["color"], cfg["tolerance"])):
            return ft
    return t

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
    s = json.dumps([VERSION, str(path), st.st_size, st.st_mtime, cfg["roi"], cfg["color"],
                    cfg["tolerance"], cfg["scan_fps"], cfg["audio_track"]])
    return hashlib.sha1(s.encode()).hexdigest()

def scan(path, cfg, progress=lambda f: None, cancel=lambda: False):
    """-> list of {"t": seconds, "png": thumbnail of the killfeed entry}"""
    cache = DATA / "scans" / (_key(path, cfg) + ".json")
    thumbs = DATA / "scans" / cache.stem
    if cache.exists():
        kills = json.loads(cache.read_text())
        if all(os.path.exists(k["png"]) for k in kills):
            progress(1.0)
            return kills
    thumbs.mkdir(parents=True, exist_ok=True)
    info = probe(path)

    fps, dur = cfg["scan_fps"], info["duration"]
    parts = SCAN_THREADS if dur > 60 else 1
    span = int(dur * fps / parts) / fps if parts > 1 else None
    seen = [0] * parts

    def chunk(i, hw):
        """Decode one slice of the clip; keep only the boxes found."""
        out = []
        start = i * span if span else 0.0
        length = span if span and i < parts - 1 else None
        for t, img in _frames(path, info, cfg["roi"], fps, start, length, hw=hw):
            if cancel():
                raise InterruptedError
            found = []
            for box in find_boxes(img, cfg["color"], cfg["tolerance"]):
                x, y, w, h = box
                found.append((box, _signature(img, box), img[y:y + h, x:x + w].copy()))
            out.append((t, found))
            seen[i] += 1
            if i == 0 and len(out) % 20 == 0 and dur:
                progress(min(0.95, sum(seen) / (dur * fps)))
        if not out and hw:   # hardware decode failed
            return chunk(i, False)
        return out

    with ThreadPoolExecutor(parts) as ex:
        chunks = list(ex.map(lambda i: chunk(i, True), range(parts)))
    if not all(chunks[:1]):
        raise ValueError("FFmpeg could not decode this clip")

    live, found = [], []   # live: [signature, last_seen, y]
    for t, boxes in (s for c in chunks for s in c):
        # remember entries for a while: they can flicker out and must not count twice
        live = [e for e in live if t - e[1] <= 12]
        used = set()
        for box, sig, crop in boxes:
            # entries only ever move up, never down
            hit = next((i for i, e in enumerate(live) if i not in used
                        and box[1] <= e[2] + 6 and _same(sig, e[0])), None)
            if hit is None:
                live.append([sig, t, box[1]])
                used.add(len(live) - 1)
                if t > 0:   # already on screen at the start = kill not in the clip
                    found.append((t, sig, crop, box[1]))
            else:
                live[hit][1:] = [t, box[1]]
                used.add(hit)

    kills = []
    for i, (t, sig, crop, y) in enumerate(found):
        if cancel():
            raise InterruptedError
        rt = _snap_to_shot(path, _refine(path, info, cfg, t, sig, y), cfg["audio_track"])
        png = str(thumbs / f"{i}.png")
        cv2.imencode(".png", crop)[1].tofile(png)
        kills.append({"t": round(rt, 3), "png": png})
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
