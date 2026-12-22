"""Final soundtrack: music + game sound around each kill, optionally de-voiced."""
import tempfile, wave
from pathlib import Path
import numpy as np
from .common import tool, run, read_audio, TEMP

SR = 48000
GAME_LEVEL = 1.25          # game sound next to the song: 1 = equally loud
MAX_GAIN = 16.0            # +24 dB; more than this would mostly raise hiss
SILENCE = 0.002            # a clip quieter than this (-54 dB) has nothing worth raising
CEILING = 0.95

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
    with tempfile.TemporaryDirectory(prefix="voice_", dir=TEMP) as d:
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

def loudness(a):
    """How loud the loud moments are: RMS of 50 ms windows, near the top of the range. Gunshots are short, so
    a plain average would mostly measure the quiet between them."""
    n = min(SR // 20, len(a))
    if not n:
        return 0.0
    power = (a[:len(a) // n * n] ** 2).mean(axis=1).reshape(-1, n).mean(axis=1)
    return float(np.sqrt(np.percentile(power, 90)))

def limit(a, ceiling=CEILING):
    """Turn down only the few milliseconds around peaks above the ceiling, so loud shots don't distort and
    don't make everything else quieter."""
    n, k = SR // 1000, 5
    blocks = -(-len(a) // n)
    if not blocks or np.abs(a).max() <= ceiling:
        return a
    peak = np.zeros(blocks * n, np.float32)
    peak[:len(a)] = np.abs(a).max(axis=1)
    peak = peak.reshape(-1, n).max(axis=1)
    near = np.lib.stride_tricks.sliding_window_view(np.pad(peak, k), 2 * k + 1).max(axis=1)
    g = np.minimum(1.0, ceiling / np.maximum(near, 1e-9))
    # averaging over a shorter span than the one searched keeps every peak under the ceiling
    g = np.convolve(np.pad(g, k - 1, mode="edge"), np.ones(2 * k - 1) / (2 * k - 1), "valid")
    g = np.interp(np.arange(len(a)), (np.arange(blocks) + 0.5) * n, g)
    return a * g[:, None].astype(np.float32)

def level_gain(a, target):
    """The gain that makes this game sound as loud as the target once its peaks are limited."""
    if loudness(a) < SILENCE:
        return 1.0
    gain = 1.0
    for _ in range(4):
        gain = min(MAX_GAIN, gain * target / max(loudness(limit(a * gain)), 1e-9))
    return gain

def mix(plan, music_path, cfg, out_wav, log=lambda s: None):
    total = int(plan["length"] * SR) + 1
    music = read_audio(music_path, SR, 2, plan["music_start"], plan["length"])
    music = np.pad(music[:total], ((0, max(0, total - len(music))), (0, 0)))
    game = np.zeros((total, 2), np.float32)
    duck = np.ones(total, np.float32)
    if cfg["game_audio"]:
        # every clip is brought to the same level, set by how loud the song is so shots are heard over it
        target = float(np.clip(loudness(music) * GAME_LEVEL, 0.24, 0.42))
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
                rv = seg.get("rev") if g is groups[-1] else None
                p0 = max(0.0, min(s0, rv["s_end"] if rv else s0) - pad)
                a = read_audio(seg["path"], SR, 2, p0, s1 + pad - p0, cfg["audio_track"])
                if not len(a):
                    continue
                if cfg["remove_voice"]:
                    a = remove_voice(a)
                # one normal-speed slice per kill, each landing on its beat
                pieces = []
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
                    # (a reverse edit stops at the turnaround; the rewind is added below)
                    end_at = rv["turn_o"] + 0.03 if rv else seg["end"] + 0.12
                    stop = int((end_at - plan["music_start"]) * SR) - at
                    pieces.append((piece[:max(0, min(total - at, stop))], at))
                    kt = int((k["out"] - plan["music_start"]) * SR)
                    duck[max(0, kt - SR // 20):kt + SR // 4] = 0.65
                gain = level_gain(np.concatenate([p for p, _ in pieces]), target)
                for piece, at in pieces:
                    piece = limit(piece * gain)
                    f = min(int(0.04 * SR), len(piece) // 2)
                    if f:
                        ramp = np.linspace(0, 1, f, dtype=np.float32)[:, None]
                        piece[:f] *= ramp
                        piece[-f:] *= ramp[::-1]
                    game[at:at + len(piece)] += piece
                if rv:
                    # the rewind: the footage's own sound played backwards along the same speed curve as
                    # the picture, so it speeds up and rises in pitch like a tape being wound back
                    o0 = int((rv["r0"] - plan["music_start"]) * SR)
                    n = int((rv["r1"] - rv["r0"]) * SR)
                    if n > 0 and o0 >= 0:
                        u = np.arange(n) / n
                        pos = (rv["s_turn"] - (rv["s_turn"] - rv["s_end"]) * u ** rv["gamma"] - p0) * SR
                        pos = np.clip(pos, 0, len(a) - 1)
                        rew = np.stack([np.interp(pos, np.arange(len(a)), a[:, c]) for c in range(a.shape[1])], axis=1)
                        rew = limit(rew.astype(np.float32) * gain) * 0.8
                        f = min(int(0.03 * SR), n // 2)
                        rew[:f] *= np.linspace(0, 1, f, dtype=np.float32)[:, None]
                        rew[-f:] *= np.linspace(1, 0, f, dtype=np.float32)[:, None]
                        m = min(n, total - o0)
                        if m > 0:
                            game[o0:o0 + m] += rew[:m]
    k = np.ones(2400, np.float32) / 2400
    duck = np.convolve(duck, k, "same")
    duck[:1200] = 1
    out = limit(music * 0.9 * duck[:, None] + game * 0.9)
    fade = min(int(1.2 * SR), total)
    out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
    write_wav(out_wav, out)
