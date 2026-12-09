"""Turn moments + beats into segments whose kills land exactly on beats."""
import numpy as np
from .common import probe
from .detect import score
from . import styles

PRE_LEN = 0.16             # output seconds of slow-mo leading into a kill
POST_LEN = 0.30            # output seconds of slow-mo between kills of one spray
SPLIT = 1.0                # kills further apart than this get separate shots

def speeds(fx):
    """-> (pre, post, tail, lead) playback speeds. Classic look at slow_amount 100:
    0.5x into a kill, 0.37x between kills, 0.4x after the last, 1.6x run-in."""
    s = fx["slow_amount"] / 100.0 if fx["slowmo"] else 0.0
    slow = lambda base: max(0.1, 1.0 - (1.0 - base) * s)
    return (slow(0.5), slow(0.11 / 0.30), slow(0.4) if fx["tail_slow"] else 1.0,
            1.6 if fx["fast_lead"] else 1.0)

def _anchors(kill_src, kill_out, start_out, end_out, dur, sp=None):
    """Piecewise-linear map output time -> source time."""
    pre_v, post_v, tail_v, lead_v = sp or speeds(styles.BALANCED)
    lead = kill_out[0] - start_out
    pre_o = min(PRE_LEN, lead * 0.5)
    pre_s = pre_o * pre_v
    pts = [(start_out, max(0.0, kill_src[0] - pre_s - (lead - pre_o) * lead_v))]
    for i, (s, o) in enumerate(zip(kill_src, kill_out)):
        prev_o, prev_s = pts[-1]
        a_o = min(PRE_LEN, (o - prev_o) * 0.5)
        a_s = min(a_o * pre_v, max(s - prev_s, 0))
        pts += [(o - a_o, max(prev_s, s - a_s)), (o, s)]
        if i + 1 < len(kill_out):
            b_o = min(POST_LEN, (kill_out[i + 1] - o) * 0.6)
            b_s = min(b_o * post_v, (kill_src[i + 1] - s) * 0.6)
            pts.append((o + b_o, s + b_s))
    last_o, last_s = pts[-1]
    pts.append((end_out, max(last_s, min(dur, last_s + (end_out - last_o) * tail_v))))
    return pts

def _clusters(kills):
    out = [[kills[0]]]
    for k in kills[1:]:
        if k["t"] - out[-1][-1]["t"] <= SPLIT:
            out[-1].append(k)
        else:
            out.append([k])
    return out

def build(moms, music, order="Auto", infos=None, start_time=0.0, fx=None):
    fx = styles.normalize(fx)
    sp = speeds(fx)
    moms = [m for m in moms if m["on"] and m["kills"]]
    if not moms:
        raise ValueError("No kills selected")
    infos = infos or {}
    for m in moms:
        if m["path"] not in infos:
            infos[m["path"]] = probe(m["path"])
    beats = np.array(music["beats"])
    step = float(np.median(np.diff(beats)))
    per = max(1, int(round(0.45 / step)))   # beats before and after each kill
    beats = np.concatenate([beats, beats[-1] + step * np.arange(1, 400)])
    last_beat = int(np.searchsorted(beats, music["duration"] - 0.2))
    drops = music["drops"]

    def impact(b):
        return float(music["impact"][min(b, len(music["impact"]) - 1)])

    if order == "Chronological":
        import os
        moms.sort(key=lambda m: (os.path.getmtime(m["path"]), m["path"], m["kills"][0]["t"]))
    elif order == "Auto":
        moms.sort(key=score)    # weakest first; the best are pulled out for drops

    def gaps(cluster):
        return [max(1, int(round((b["t"] - a["t"]) / step))) for a, b in zip(cluster, cluster[1:])]

    def length(m):
        return sum(2 * per + sum(gaps(c)) for c in _clusters(m["kills"]))

    # skip a long intro if there is less footage than song
    need = sum(length(m) for m in moms)
    cursor = max(0, int(np.searchsorted(beats, start_time, side="left")))
    if start_time <= 0 and drops and need < last_beat:
        cursor = max(0, min(drops[0] - 8 * per, last_beat - need))

    segs, queue = [], list(moms)
    while queue and cursor < last_beat - 2 * per:
        nxt = next((d for d in drops if d >= cursor + per), None)
        pick = 0
        if order == "Auto" and nxt is not None:
            if nxt - cursor <= 3 * per:
                pick = len(queue) - 1
            else:   # weakest moment that still leaves room to run into the drop
                fits = [i for i, m in enumerate(queue) if length(m) <= nxt - cursor - per]
                pick = fits[0] if fits else len(queue) - 1
        m = queue.pop(pick)
        for ci, c in enumerate(_clusters(m["kills"])):
            lead = per
            nxt = next((d for d in drops if d >= cursor + per), None)
            # if another shot can't fit before the drop, put one of this shot's kills on it
            if nxt is not None and cursor + 2 * per + sum(gaps(c)) > nxt - per:
                for off in np.cumsum([0] + gaps(c)):
                    if per <= nxt - cursor - off <= 3 * per:
                        lead = int(nxt - cursor - off)
                        break
            kb = [cursor + lead]
            for g in gaps(c):
                kb.append(kb[-1] + g)
            end = kb[-1] + per
            if kb[-1] >= last_beat:
                break
            ko = [float(beats[b]) for b in kb]
            dur = infos[m["path"]]["duration"] - 0.02
            # the kill moment (slow-mo, effects, gunshot slice) happens kill_offset after the detected time
            ks = [min(dur, max(0.0, k["t"] + fx["kill_offset"])) for k in c]
            start_o, end_o = float(beats[cursor]), min(float(beats[end]), music["duration"])
            segs.append({
                "path": m["path"], "start": start_o, "end": end_o,
                "hit_in": impact(cursor), "hit_out": impact(end),   # strength of each transition
                "kills": [{"out": o, "src": s, "drop": b in drops,
                           "impact": impact(b)}
                          for o, b, s in zip(ko, kb, ks)],
                "anchors": _anchors(ks, ko, start_o, end_o, dur, sp),
            })
            cursor = end
    if not segs:
        raise ValueError("The song is too short for these moments")
    t0 = segs[0]["start"]
    # video files the song ended before reaching at all; one used in part counts as used
    used = {s["path"] for s in segs}
    return {"segments": segs, "music_start": t0, "length": segs[-1]["end"] - t0,
            "unused": [p for p in dict.fromkeys(m["path"] for m in moms) if p not in used]}

def src_time(seg, t):
    o, s = zip(*seg["anchors"])
    return float(np.interp(t, o, s))
