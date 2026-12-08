import json, os, subprocess, sys
from pathlib import Path
import numpy as np

FROZEN = getattr(sys, "frozen", False)
ROOT = Path(sys.executable).parent if FROZEN else Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "FragForge"
DATA.mkdir(parents=True, exist_ok=True)
NOWIN = 0x08000000 if os.name == "nt" else 0

DEFAULTS = {
    # killfeed search area as fractions of the video frame: x, y, w, h
    "roi": [0.62, 0.045, 0.38, 0.28],
    "color": [180, 30, 30],   # RGB of the red outline around your kills
    "tolerance": 50,
    "scan_fps": 4,
    "ratio": "16:9", "order": "Auto", "intensity": 80,
    "game_audio": True, "remove_voice": False, "audio_track": 1,
}

def load_cfg():
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads((DATA / "settings.json").read_text()))
    except Exception:
        pass
    return cfg

def save_cfg(cfg):
    (DATA / "settings.json").write_text(json.dumps(cfg, indent=1))

def tool(name):
    exe = name + (".exe" if os.name == "nt" else "")
    p = ROOT / "bin" / exe
    if p.exists():
        return str(p)
    # ffmpeg/ffprobe may come from PATH when running from source
    from shutil import which
    return which(name)

def popen(args, **kw):
    kw.setdefault("creationflags", NOWIN)
    return subprocess.Popen(args, **kw)

def run(args, **kw):
    kw.setdefault("creationflags", NOWIN)
    kw.setdefault("capture_output", True)
    return subprocess.run(args, **kw)

def probe(path):
    r = run([tool("ffprobe"), "-v", "error", "-print_format", "json",
             "-show_streams", "-show_format", str(path)])
    j = json.loads(r.stdout or b"{}")
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), None)
    if not v:
        raise ValueError(f"No video stream in {Path(path).name}")
    def rate(s):
        a, _, b = (s or "0/1").partition("/")
        return float(a) / float(b or 1) if float(b or 1) else 0.0
    fps = rate(v.get("avg_frame_rate")) or rate(v.get("r_frame_rate")) or 60.0
    return {
        "w": int(v["width"]), "h": int(v["height"]), "fps": fps,
        "duration": float(j["format"].get("duration", 0)),
        "audio_tracks": sum(s.get("codec_type") == "audio" for s in j["streams"]),
    }

def read_audio(path, rate, channels=1, start=0.0, dur=None, track=1):
    """float32 array (n, channels); empty if there is no such audio track."""
    a = [tool("ffmpeg"), "-v", "error"]
    if start > 0:
        a += ["-ss", f"{start:.4f}"]
    a += ["-i", str(path)]
    if dur is not None:
        a += ["-t", f"{dur:.4f}"]
    a += ["-map", f"0:a:{track-1}?", "-vn", "-ac", str(channels), "-ar", str(rate), "-f", "f32le", "-"]
    r = run(a)
    return np.frombuffer(r.stdout, np.float32).reshape(-1, channels).copy()

def read_exact(pipe, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = pipe.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)
