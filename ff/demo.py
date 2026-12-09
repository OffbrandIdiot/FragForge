"""Demo mode: a built-in clip taken through the whole pipeline (scan, plan, render) so styles, the kill
delay and different songs can be tried without touching your own footage."""
import re
from pathlib import Path
import numpy as np
from .common import DATA, ROOT
from . import audio, detect, music, plan, render

CLIP = ROOT / "assets" / "demo.mp4"      # 22 s of 1080p150 gameplay, 3 kills (a pair, then a lone one)
BEAT_VERSION = 1

def available():
    return CLIP.is_file()

def demo_folder(output_dir=None, create=True):
    """Where demo videos are saved: <output folder>\\Demos, else Videos\\FragForge Demos, else the app's
    own data folder (Videos can be missing or redirected to a drive that isn't there, so each place is
    really tried before it is used)."""
    options = ([Path(output_dir) / "Demos"] if output_dir else []) + [
        Path.home() / "Videos" / "FragForge Demos", DATA / "Demos"]
    for p in options[:-1]:
        try:
            p.mkdir(parents=True, exist_ok=True)
            return p
        except OSError:
            continue
    options[-1].mkdir(parents=True, exist_ok=True)
    return options[-1]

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

def run(cfg, song, out, start=0.0, repeat=1, progress=lambda f: None, log=lambda s: None,
        cancel=lambda: False):
    """Scan the built-in clip, plan it onto the song and render. -> {"out", "length", "kills"}"""
    if not available():
        raise FileNotFoundError("The built-in demo clip is missing (assets/demo.mp4). Run build.bat again.")
    cfg = dict(cfg, audio_track=1)           # the demo clip has a single audio track
    log("Scanning the built-in clip for kills...")
    kills = detect.scan(str(CLIP), cfg, lambda f: progress(0.1 * f), cancel)
    if not kills:
        raise ValueError("No kills found in the demo clip.")
    log(f"  {len(kills)} kills found")
    moms = [m for _ in range(max(1, repeat)) for m in detect.moments(str(CLIP), kills)]
    log("Listening to the song...")
    mus = music.analyze(song)
    log(f"  {mus['bpm']:.0f} BPM, {len(mus['drops'])} drops found")
    progress(0.15)
    p = plan.build(moms, mus, "Chronological", start_time=float(start), fx=cfg.get("fx"))
    log(f"Rendering {p['length']:.1f} s ({len(p['segments'])} shots)...")
    render.render(p, song, out, cfg, lambda f: progress(0.15 + 0.85 * f), log, cancel)
    return {"out": out, "length": p["length"], "kills": len(kills) * max(1, repeat)}
