"""Turn moments + beats into segments whose kills land exactly on beats."""
import numpy as np
from .common import probe
from .detect import score

SLOW_PRE = (0.16, 0.08)    # (output seconds, source seconds) before the shot: 0.5x
SLOW_POST = (0.30, 0.11)   # between kills of one spray
TAIL_SPEED = 0.4           # slow-mo from the last kill until the cut
LEAD_SPEED = 1.6           # fast run-in
SPLIT = 1.0                # kills further apart than this get separate shots

def _anchors(kill_src, kill_out, start_out, end_out, dur):
    """Piecewise-linear map output time -> source time."""
    lead = kill_out[0] - start_out
    pre_o = min(SLOW_PRE[0], lead * 0.5)
    pre_s = pre_o * SLOW_PRE[1] / SLOW_PRE[0]
    pts = [(start_out, max(0.0, kill_src[0] - pre_s - (lead - pre_o) * LEAD_SPEED))]
    for i, (s, o) in enumerate(zip(kill_src, kill_out)):
        prev_o, prev_s = pts[-1]
        a_o = min(SLOW_PRE[0], (o - prev_o) * 0.5)
        a_s = min(a_o * SLOW_PRE[1] / SLOW_PRE[0], max(s - prev_s, 0))
        pts += [(o - a_o, max(prev_s, s - a_s)), (o, s)]
        if i + 1 < len(kill_out):
            b_o = min(SLOW_POST[0], (kill_out[i + 1] - o) * 0.6)
            b_s = min(b_o * SLOW_POST[1] / SLOW_POST[0], (kill_src[i + 1] - s) * 0.6)
            pts.append((o + b_o, s + b_s))
    last_o, last_s = pts[-1]
    pts.append((end_out, max(last_s, min(dur, last_s + (end_out - last_o) * TAIL_SPEED))))
    return pts

def _clusters(kills):
    out = [[kills[0]]]
    for k in kills[1:]:
        if k["t"] - out[-1][-1]["t"] <= SPLIT:
            out[-1].append(k)
        else:
            out.append([k])
    return out

def build(moms, music, order="Auto", infos=None, start_time=0.0):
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
            start_o, end_o = float(beats[cursor]), min(float(beats[end]), music["duration"])
            segs.append({
                "path": m["path"], "start": start_o, "end": end_o,
                "hit_in": impact(cursor), "hit_out": impact(end),   # strength of each transition
                "kills": [{"out": o, "src": k["t"], "drop": b in drops,
                           "impact": impact(b)}
                          for o, b, k in zip(ko, kb, c)],
                "anchors": _anchors([k["t"] for k in c], ko, start_o, end_o,
                                    infos[m["path"]]["duration"] - 0.02),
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
