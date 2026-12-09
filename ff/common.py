import json, os, subprocess, sys
from pathlib import Path
import numpy as np
from . import styles

FROZEN = getattr(sys, "frozen", False)
ROOT = Path(sys.executable).parent if FROZEN else Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "FragForge"
DATA.mkdir(parents=True, exist_ok=True)
NOWIN = 0x08000000 if os.name == "nt" else 0

DEFAULTS = {
    "ratio": "16:9", "order": "Auto", "intensity": 80,
    "game_audio": True, "remove_voice": False, "audio_track": 1,
    "style": styles.DEFAULT_STYLE, "fx": styles.PRESETS[styles.DEFAULT_STYLE]["fx"],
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
        "w": int(v["width"]), "h": int(v["height"]), "fps": fps, "codec": v.get("codec_name", ""),
        "duration": float(j["format"].get("duration", 0)),
        "audio_tracks": sum(s.get("codec_type") == "audio" for s in j["streams"]),
    }

def prefer_hw_decode(info):
    """Hardware decode has ~1 s start-up cost per FFmpeg launch and, for 1080p H.264, a fast CPU
    decodes faster than NVDEC (measured on a Ryzen 7 5800XT + RTX 3090: ~1.8x for scanning).
    Use the GPU for what a CPU struggles with: HEVC/AV1/VP9 and anything above 1440p."""
    return info.get("codec", "h264") != "h264" or info["w"] * info["h"] > 2560 * 1440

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
