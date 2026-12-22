import json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from . import styles

FROZEN = getattr(sys, "frozen", False)
ROOT = Path(sys.executable).parent if FROZEN else Path(__file__).resolve().parent.parent
OLD_DATA = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "FragForge"

def _home():
    """Everything the app keeps lives in the folder with the exe (the repo when run from source), so
    nothing is scattered around the PC. FRAGFORGE_HOME overrides it (tests); if the exe folder can't be
    written to, the old %LOCALAPPDATA%\\FragForge is used instead."""
    env = os.environ.get("FRAGFORGE_HOME")
    for p in ([Path(env)] if env else []) + [ROOT, OLD_DATA]:
        try:
            (p / "data").mkdir(parents=True, exist_ok=True)
            probe = p / "data" / ".write_test"
            probe.write_bytes(b"")
            probe.unlink()
            return p
        except OSError:
            continue
    raise OSError("FragForge can't write to its own folder: " + str(ROOT))

HOME = _home()
DATA = HOME / "data"           # settings, scan cache, error log, generated test beat
TEMP = DATA / "temp"           # render/voice scratch files, cleared on start
EDITS = HOME / "Edits"         # finished edits wait here until you export them
DEMOS = HOME / "Demos"
for _d in (TEMP, EDITS, DEMOS):
    _d.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(TEMP)   # anything that asks for a temp file lands in the app folder, not %TEMP%
os.environ["TMP"] = os.environ["TEMP"] = str(TEMP)   # same for the tools it launches
for _old in TEMP.iterdir():   # left behind by a crash or a force-close; another open copy keeps its recent ones
    try:
        if time.time() - _old.stat().st_mtime > 6 * 3600:
            shutil.rmtree(_old) if _old.is_dir() else _old.unlink()
    except OSError:
        pass
if not os.environ.get("FRAGFORGE_HOME") and not (DATA / "settings.json").exists() \
        and (OLD_DATA / "settings.json").is_file() and DATA != OLD_DATA / "data":
    try:                       # bring settings over from where older versions kept them
        shutil.copy2(OLD_DATA / "settings.json", DATA / "settings.json")
    except OSError:
        pass
NOWIN = 0x08000000 if os.name == "nt" else 0

DEFAULTS = {
    "ratio": "16:9", "order": "Auto", "intensity": 80,
    "game_audio": True, "remove_voice": False, "audio_track": 1,
    "style": styles.DEFAULT_STYLE, "fx": styles.PRESETS[styles.DEFAULT_STYLE]["fx"],
}

def load_cfg():
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads((DATA / "settings.json").read_text(encoding="utf-8")))
    except Exception:
        pass
    cfg.pop("lyrics", None)     # a removed feature
    if "output_dir" in cfg:     # older versions saved straight to a fixed folder; it is now the export start
        cfg.setdefault("export_dir", cfg.pop("output_dir"))
    if "output_name" in cfg:
        cfg.setdefault("export_name", cfg.pop("output_name"))
    return cfg

def save_cfg(cfg):
    tmp = DATA / "settings.json.tmp"        # written aside first, so a crash can't leave a cut-off file
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    os.replace(tmp, DATA / "settings.json")

def tool(name):
    exe = name + (".exe" if os.name == "nt" else "")
    for folder in ("bin", "bin_cache"):          # bin_cache: running from source after build.bat
        p = ROOT / folder / exe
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

META_KEY = "fragforge"

def meta_args(state=None):
    """FFmpeg output options: faststart, plus the extension data as a tag inside the MP4 itself."""
    if not state:
        return ["-movflags", "+faststart"]
    return ["-movflags", "+faststart+use_metadata_tags",
            "-metadata", META_KEY + "=" + json.dumps(state, separators=(",", ":"))]

def read_meta(path):
    """Extension data of a FragForge edit: from the MP4's own tags, else an old .fragforge.json sidecar."""
    r = run([tool("ffprobe"), "-v", "error", "-show_entries", "format_tags", "-of", "json", str(path)])
    try:
        tags = json.loads(r.stdout or b"{}").get("format", {}).get("tags", {})
        raw = next((v for k, v in tags.items() if k.lower() == META_KEY), None)
        if raw:
            return json.loads(raw)
    except ValueError:
        pass
    sidecar = Path(str(path) + ".fragforge.json")
    if sidecar.is_file():
        return json.loads(sidecar.read_text(encoding="utf-8"))
    return None

def unique_path(path):
    """path, or 'name (2).mp4', 'name (3).mp4'... so nothing is overwritten."""
    path = Path(path)
    n = 2
    out = path
    while out.exists():
        out = path.with_name(f"{path.stem} ({n}){path.suffix}")
        n += 1
    return out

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
