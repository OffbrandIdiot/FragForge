"""Which graphics card FragForge uses.

list_gpus()  - the cards in this PC, read from the frame-generation tool's Vulkan device list (cached).
choose()     - the card picked in settings ("Auto" = let each part choose its best).
What the choice controls:
  * the video encoder (NVENC / AMD AMF / Intel Quick Sync, and which NVIDIA card)
  * frame generation (RIFE runs on that card)
  * the effects drawing: Windows' per-app graphics preference is set for FragForge. OpenGL can't be pointed at
    one card from inside the program, so this one is a request to Windows and is applied when FragForge starts."""
import json, os, re, subprocess, sys, tempfile
from pathlib import Path
from .common import DATA, NOWIN, tool

CACHE = DATA / "gpus.json"
CURRENT = None            # the card picked for the render in progress, or None for Auto

def vendor(name):
    n = name.lower()
    if "nvidia" in n or "geforce" in n or "rtx" in n or "gtx" in n:
        return "nvidia"
    if "amd" in n or "radeon" in n:
        return "amd"
    if "intel" in n:
        return "intel"
    return "other"

def _read():
    exe = tool("rife-ncnn-vulkan")
    if not exe:
        return []
    with tempfile.TemporaryDirectory(dir=str(DATA)) as d:
        (Path(d) / "i").mkdir()
        (Path(d) / "o").mkdir()
        r = subprocess.run([exe, "-i", str(Path(d) / "i"), "-o", str(Path(d) / "o"), "-v", "-m",
                            str(Path(exe).parent / "rife-v4.6")], capture_output=True, creationflags=NOWIN,
                           timeout=60)
    text = (r.stdout + r.stderr).decode(errors="ignore")
    out = {}
    for idx, name in re.findall(r"^\[(\d+) (.+?)\]\s+queueC", text, re.M):
        low = name.lower()
        if low.startswith("microsoft") or "llvmpipe" in low or "swiftshader" in low:
            continue           # software copies of the real cards
        out[int(idx)] = name
    return [{"name": n, "vk": i, "vendor": vendor(n)} for i, n in sorted(out.items())]

def list_gpus(refresh=False):
    if not refresh and CACHE.exists():
        try:
            return json.loads(CACHE.read_text())
        except Exception:
            pass
    try:
        gpus = _read()
    except Exception:
        gpus = []
    if gpus:
        CACHE.write_text(json.dumps(gpus))
    return gpus

def choose(cfg):
    """-> the selected card {"name","vk","vendor","nv"} or None for Auto. nv = its place among NVIDIA cards."""
    want = (cfg or {}).get("gpu") or "Auto"
    if want == "Auto":
        return None
    gpus = list_gpus()
    for g in gpus:
        if g["name"] == want:
            nv = [x for x in gpus if x["vendor"] == "nvidia"]
            return dict(g, nv=nv.index(g) if g in nv else 0, first=g is gpus[0])
    return None

def set_windows_preference(sel):
    """Ask Windows to run FragForge on the chosen card (Settings > System > Display > Graphics does the same).
    The first card in the list is the 'high performance' one, any other is 'power saving'. Auto takes back
    only what FragForge itself set, never a preference made by hand in Windows."""
    if os.name != "nt":
        return
    try:
        import winreg
        key = winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\DirectX\UserGpuPreferences")
        exe, note = sys.executable, DATA / "gpu_preference.txt"      # note: the value FragForge last wrote
        if sel is None:
            if note.exists():
                try:
                    if winreg.QueryValueEx(key, exe)[0] == note.read_text():
                        winreg.DeleteValue(key, exe)
                except OSError:
                    pass
                note.unlink(missing_ok=True)
        else:
            value = f"GpuPreference={2 if sel['first'] else 1};"
            winreg.SetValueEx(key, exe, 0, winreg.REG_SZ, value)
            note.write_text(value)
        winreg.CloseKey(key)
    except OSError:
        pass
