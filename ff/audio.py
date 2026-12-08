"""Final soundtrack: music + game sound around each kill, optionally de-voiced."""
import subprocess, tempfile, wave
from pathlib import Path
import numpy as np
from .common import tool, run, read_audio

SR = 48000

def write_wav(path, a):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(a.shape[1])
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())

def voice_tool():
    return tool("deep-filter")

def remove_voice(a):
    """DeepFilterNet estimates the speech; subtract it and keep what's left."""
    exe = voice_tool()
    if not exe or not len(a):
        return a
    out = a.copy()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "out").mkdir()
        for c in range(a.shape[1]):
            src = d / f"c{c}.wav"
            write_wav(src, a[:, c:c + 1])
            r = run([exe, "-D", "-o", str(d / "out"), str(src)])
            res = d / "out" / src.name
            if r.returncode or not res.exists():
                raise RuntimeError("Voice removal failed: " + r.stderr.decode(errors="ignore")[-300:])
            speech = read_audio(res, SR)[:, 0]
            n = min(len(speech), len(a))
            out[:n, c] = a[:n, c] - speech[:n]
    return out

def mix(plan, music_path, cfg, out_wav, log=lambda s: None):
    total = int(plan["length"] * SR) + 1
    music = read_audio(music_path, SR, 2, plan["music_start"], plan["length"])
    music = np.pad(music[:total], ((0, max(0, total - len(music))), (0, 0)))
    game = np.zeros((total, 2), np.float32)
    duck = np.ones(total, np.float32)
    if cfg["game_audio"]:
        pad = 1.0   # context for the voice model, trimmed off again
        for seg in plan["segments"]:
            # merge nearby kills so the same shots are never layered twice
            groups = []
            for k in seg["kills"]:
                if groups and k["src"] - groups[-1][-1]["src"] < 1.3:
                    groups[-1].append(k)
                else:
                    groups.append([k])
            for g in groups:
                first = g[0]
                s0 = max(0.0, first["src"] - 0.5)
                s1 = g[-1]["src"] + 0.8
                p0 = max(0.0, s0 - pad)
                a = read_audio(seg["path"], SR, 2, p0, s1 + pad - p0, cfg["audio_track"])
                if not len(a):
                    continue
                if cfg["remove_voice"]:
                    a = remove_voice(a)
                # one normal-speed slice per kill, each landing on its beat
                for i, k in enumerate(g):
                    b0 = s0 if i == 0 else k["src"] - 0.08
                    b1 = g[i + 1]["src"] - 0.08 if i + 1 < len(g) else s1
                    piece = a[int((b0 - p0) * SR):int((b1 - p0) * SR)].copy()
                    at = int((k["out"] - plan["music_start"] - (k["src"] - b0)) * SR)
                    if i + 1 < len(g):   # don't run into the next kill's slice
                        room = int((g[i + 1]["out"] - plan["music_start"] - 0.08) * SR) - at
                        piece = piece[:max(0, room)]
                    if at < 0:
                        piece, at = piece[-at:], 0
                    # stop with the shot so old gunfire doesn't bleed into the next kill
                    stop = int((seg["end"] - plan["music_start"] + 0.12) * SR) - at
                    piece = piece[:max(0, min(total - at, stop))]
                    f = min(int(0.04 * SR), len(piece) // 2)
                    if f:
                        ramp = np.linspace(0, 1, f, dtype=np.float32)[:, None]
                        piece[:f] *= ramp
                        piece[-f:] *= ramp[::-1]
                    game[at:at + len(piece)] += piece
                    kt = int((k["out"] - plan["music_start"]) * SR)
                    duck[max(0, kt - SR // 20):kt + SR // 4] = 0.65
    k = np.ones(2400, np.float32) / 2400
    duck = np.convolve(duck, k, "same")
    duck[:1200] = 1
    out = music * 0.9 * duck[:, None] + game * 0.9
    fade = min(int(1.2 * SR), total)
    out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
    peak = np.abs(out).max()
    if peak > 0.98:
        out *= 0.98 / peak
    write_wav(out_wav, out)
