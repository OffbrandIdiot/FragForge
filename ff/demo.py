"""Demo mode: your two example clips (a one tap and a spray) taken through the whole pipeline, to try
effects, timing and songs quickly and to tune the kill-type detection to your recordings."""
import re
from pathlib import Path
import numpy as np
from .common import DATA, DEMOS, ROOT
from . import audio, detect, killtype, music, plan, render

CLIP = ROOT / "assets" / "demo.mp4"      # built-in gameplay, the picture behind the Advanced previews
BEAT_VERSION = 1

def demo_folder():
    """Demo videos are saved in the Demos folder next to the exe."""
    DEMOS.mkdir(parents=True, exist_ok=True)
    return DEMOS

def demo_name(style, song_name, offset):
    from datetime import datetime
    clean = lambda s: re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")[:40] or "x"
    return f"demo_{clean(style)}_{clean(song_name)}_{offset:+.2f}s_{datetime.now():%H%M%S}.mp4"

def test_beat():
    """A generated 128 BPM track (quiet 4-bar intro, drop, breakdown, second drop). Made once, then reused."""
    path = DATA / f"test_beat_v{BEAT_VERSION}.wav"
    if path.exists():
        return str(path)
    sr, bpm, bars = audio.SR, 128, 20
    beat = 60.0 / bpm
    n = int((bars * 4 * beat + 1.5) * sr)
    mono = np.zeros(n, np.float32)
    rng = np.random.default_rng(7)
    ts = lambda d: np.arange(int(d * sr)) / sr

    def put(sig, at, gain=1.0):
        i = int(at * sr)
        if i < n:
            seg = sig[:n - i]
            mono[i:i + len(seg)] += seg * gain

    def kick():
        t = ts(0.4)
        return np.sin(2 * np.pi * np.cumsum(45 + 110 * np.exp(-t * 28)) / sr) * np.exp(-t * 9)

    def snare():
        t = ts(0.22)
        return rng.standard_normal(len(t)) * np.exp(-t * 22) * 0.6 + np.sin(2 * np.pi * 185 * t) * np.exp(-t * 25) * 0.5

    def hat(d=0.05, k=90):
        t = ts(d)
        return np.diff(rng.standard_normal(len(t)), prepend=0) * np.exp(-t * k) * 0.25

    def bass(freq, d=beat / 2):
        t = ts(d)
        return np.sin(2 * np.pi * freq * t) * np.minimum(1, t * 80) * np.exp(-t * 3)

    notes = [55.0, 55.0, 65.4, 49.0]
    for bar in range(bars):
        intro = bar < 4
        breakdown = 12 <= bar < 15
        for b in range(4):
            tb = (bar * 4 + b) * beat
            if intro:
                if b % 2 == 0:
                    put(kick(), tb, 0.35)
                put(hat(), tb + beat / 2, 0.5)
                continue
            put(kick(), tb, 1.0)
            if breakdown:
                continue
            if b in (1, 3):
                put(snare(), tb, 0.9)
            put(hat(), tb, 0.5)
            put(hat(), tb + beat / 2, 0.8)
            put(bass(notes[b]), tb, 0.55)
            put(bass(notes[b]), tb + beat / 2, 0.4)
        if bar == 3 or bar == 14:      # riser into each drop
            t = ts(4 * beat)
            put(np.diff(rng.standard_normal(len(t)), prepend=0) * np.linspace(0, 1, len(t)) ** 2, bar * 4 * beat, 0.35)
        if bar in (4, 15):             # crash on each drop
            put(hat(1.5, 3) * 1.6, bar * 4 * beat, 1.0)
    mono *= 0.9 / max(1e-6, np.abs(mono).max())
    audio.write_wav(path, np.stack([mono, mono], axis=1))
    return str(path)

def analyze(paths, cfg, progress=lambda f: None, log=lambda s: None, cancel=lambda: False):
    """Find the kill in each of your demo clips and work out what kind it is from the sound.
    -> {"slots": [{"path", "kill", "type"}], "cal": limits or None}. The clips can be given in any order."""
    cfg = dict(cfg, audio_track=cfg.get("audio_track", 1))
    found = []
    for n, path in enumerate(paths):
        log(f"Looking for the kill in {Path(path).name}...")
        kills = detect.scan(str(path), cfg, lambda f, n=n: progress((n + f) / len(paths)), cancel)
        if not kills:
            raise ValueError(f"No kill found in {Path(path).name}. Your team icon must be visible at the "
                             "bottom middle of the recording.")
        found.append(kills[-1])           # a demo clip ends with its kill
    ids = killtype.assign(found)
    cal = killtype.calibrate(found, ids) if len(found) == 2 else None
    slots = [{"path": str(p), "kill": k, "type": t} for p, k, t in zip(paths, found, ids)]
    for sl in slots:
        log(f"  {Path(sl['path']).name}: {killtype.NAMES[sl['type']]} "
            f"({sl['kill'].get('shots', 0)} shots)")
    return {"slots": slots, "cal": cal}

def run(cfg, song, out, slots, start=0.0, scale=1.0, progress=lambda f: None, log=lambda s: None,
        cancel=lambda: False):
    """One short shot per clip (one tap, then spray), planned onto the song and rendered with
    each kill's own effect settings. -> {"out", "length", "kills"}"""
    order = {t: i for i, t in enumerate(killtype.IDS)}
    slots = sorted(slots, key=lambda sl: order[sl["type"]])
    moms = [{"path": sl["path"], "kills": [dict(sl["kill"], type=sl["type"])], "star": False, "on": True}
            for sl in slots]
    log("Listening to the song...")
    mus = music.analyze(song)
    log(f"  {mus['bpm']:.0f} BPM, {len(mus['drops'])} drops found")
    progress(0.05)
    p = plan.build(moms, mus, "Manual", start_time=float(start), fx=cfg.get("fx"))
    log(f"Rendering {p['length']:.1f} s ({len(p['segments'])} shots)...")
    render.render(p, song, out, cfg, lambda f: progress(0.05 + 0.95 * f), log, cancel, scale=scale)
    return {"out": out, "length": p["length"], "kills": len(moms)}
