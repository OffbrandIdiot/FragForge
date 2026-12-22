"""Tell kinds of kill apart from the clip's own sound: a one tap or a spray.

measure()   - how many gunshots led up to the kill.
label()     - "onetap" or "spray" from that count and the calibration.
calibrate() - works the limit out from the two demo clips (one tap, spray), so real edits use a limit that
              fits this person's recordings and volume settings. Without it the default is a rough guess."""
import numpy as np
from .common import read_audio

SR = 24000
IDS = ("onetap", "spray")
NAMES = {"onetap": "One tap", "spray": "Spray kill"}
DEFAULT_CAL = {"spray_shots": 3}
LOOK_BACK = 1.2      # seconds of gunfire counted before the kill
SHOT_GAP = 0.05      # two shots closer than this count as one

def _envelope(a, hop=240):
    n = len(a) // hop * hop
    d = np.diff(a[:n], prepend=a[0])
    return np.sqrt((d.reshape(-1, hop) ** 2).mean(axis=1)), hop / SR

def count_shots(a):
    """Sharp loud onsets in a mono clip = gunshots. Quiet footsteps and music beds don't reach the bar."""
    e, step = _envelope(a)
    if len(e) < 8:
        return 0
    rise = np.maximum(np.diff(e, prepend=e[0]), 0)
    bar = max(0.3 * rise.max(), 5 * (np.median(rise) + 1e-6))
    hits, last = 0, -9.0
    for i in np.flatnonzero(rise >= bar):
        if i > 0 and rise[i] < rise[i - 1]:
            continue                         # not the top of the rise
        if i * step - last >= SHOT_GAP:
            hits += 1
            last = i * step
    return hits

def measure(path, t, track=1):
    """-> {"shots": int} around kill time t (seconds)."""
    try:
        start = max(0.0, t - LOOK_BACK)
        a = read_audio(path, SR, 1, start, LOOK_BACK + 0.4, track)[:, 0]
        if not len(a):
            return {"shots": 1}
        cut = int((t - start) * SR)
        return {"shots": count_shots(a[:cut + int(0.05 * SR)])}
    except Exception:
        return {"shots": 1}

def label(kill, cal=None):
    cal = dict(DEFAULT_CAL, **(cal or {}))
    return "spray" if kill.get("shots", 1) >= cal["spray_shots"] else "onetap"

def assign(found):
    """found: measurements [{"shots"}, ...] in any order -> ids. With two clips the one with fewer shots is the
    one tap; ranking them against each other works whatever the volume or recording settings."""
    if len(found) < 2:
        return [label(f) for f in found]
    low = min(range(len(found)), key=lambda i: found[i]["shots"])
    return ["onetap" if i == low else "spray" for i in range(len(found))]

def calibrate(found, ids):
    """The shot count that separates the demo clips. -> cal dict, or None if they can't be told apart."""
    by = {i: m for i, m in zip(ids, found) if i}
    if "onetap" in by and "spray" in by and by["spray"]["shots"] > by["onetap"]["shots"]:
        lo, hi = by["onetap"]["shots"], by["spray"]["shots"]
        return {"spray_shots": max(2, int((lo + hi) / 2 + 0.99))}
    return None
