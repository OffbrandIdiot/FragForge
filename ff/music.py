"""Beats, drops and how hard each beat hits (numpy only)."""
import numpy as np
from .common import read_audio

SR, HOP, N = 22050, 512, 2048

def analyze(path):
    y = read_audio(path, SR)[:, 0]
    if len(y) < SR * 8:
        raise ValueError("The song needs to be at least 8 seconds of audio")
    pad = np.pad(y, N // 2)
    frames = np.lib.stride_tricks.sliding_window_view(pad, N)[::HOP]
    win = np.hanning(N).astype(np.float32)
    spec = np.concatenate([np.abs(np.fft.rfft(frames[i:i + 1000] * win)) for i in range(0, len(frames), 1000)])
    log = np.log1p(spec)
    onset = np.maximum(np.diff(log, axis=0, prepend=log[:1]), 0).mean(axis=1)
    low = spec[:, : int(200 * N / SR)].mean(axis=1)
    rms = np.sqrt((frames[:, ::4] ** 2).mean(axis=1))
    fps = SR / HOP

    o = onset - np.convolve(onset, np.ones(43) / 43, "same")
    o = np.maximum(o, 0)
    o /= o.std() + 1e-9
    size = 1 << int(np.ceil(np.log2(2 * len(o))))
    ac = np.fft.irfft(np.abs(np.fft.rfft(o, size)) ** 2)
    lags = np.arange(int(fps * 60 / 190), int(fps * 60 / 70) + 1)
    weight = np.exp(-0.5 * (np.log2(60 * fps / lags / 130) / 0.9) ** 2)
    i = int((ac[lags] * weight).argmax())
    period = float(lags[i])
    if 0 < i < len(lags) - 1:   # sub-frame tempo
        a, b, c = ac[lags[i] - 1], ac[lags[i]], ac[lags[i] + 1]
        period += 0.5 * (a - c) / (a - 2 * b + c - 1e-9)

    # Ellis dynamic-programming beat tracker
    s = o.copy()
    back = np.full(len(o), -1)
    lo, hi = int(round(period / 2)), int(round(period * 2))
    pen = -100 * np.log(np.arange(hi, lo - 1, -1) / period) ** 2
    for t in range(hi, len(o)):
        v = s[t - hi:t - lo + 1] + pen
        j = int(v.argmax())
        s[t] = o[t] + v[j]
        back[t] = t - hi + j
    t = len(o) - int(period) + int(s[-int(period):].argmax())
    beats = []
    while t >= 0:
        beats.append(t)
        t = back[t]
    beats = np.array(beats[::-1])
    times = beats / fps
    # extend the grid backwards to the start of the song
    step = period / fps
    while times[0] - step >= 0:
        times = np.insert(times, 0, times[0] - step)

    def per_beat(x):
        idx = np.clip((times * fps).astype(int), 0, len(x) - 1)
        end = np.append(idx[1:], min(len(x), idx[-1] + int(period)))
        return np.array([x[a:max(b, a + 1)].mean() for a, b in zip(idx, end)])

    e, bass = per_beat(rms), per_beat(low)
    e = e / (np.percentile(e, 95) + 1e-9)
    bass = bass / (np.percentile(bass, 95) + 1e-9)
    mix = 0.5 * e + 0.5 * bass
    jump = np.array([mix[i:i + 8].mean() - mix[max(0, i - 8):i].mean() if i >= 4 else 0
                     for i in range(len(mix))])
    drops = []
    for i in np.argsort(jump)[::-1]:
        if jump[i] < 0.12 or len(drops) >= 6:
            break
        if all(abs(i - d) >= 24 for d in drops):
            drops.append(int(i))
    # how hard each beat hits: mostly how loud that part is, then how sharp the attack is
    near = int(0.07 * fps) + 1
    hit = np.array([onset[max(0, i - near):i + near + 1].max(initial=0)
                    for i in (times * fps).astype(int)])
    hit = hit / (np.percentile(hit, 95) + 1e-9)
    raw = mix * (0.6 + 0.4 * np.clip(hit, 0, 1))
    impact = 0.2 + 0.8 * np.clip((raw - 0.15) / 0.7, 0, 1) ** 1.3   # never fully flat
    # where the sound really stops: many files end in seconds of silence, and the edit must not run into it
    loud = np.nonzero(rms > np.percentile(rms, 95) * 0.01)[0]       # above -40 dB of the loud parts
    end = min(len(y) / SR, (loud[-1] + 1) * HOP / SR + 0.3) if len(loud) else len(y) / SR
    return {"beats": times.tolist(), "impact": impact.tolist(),
            "drops": sorted(drops), "bpm": 60 / step, "duration": len(y) / SR, "end": end}
