"""Turn moments + beats into segments whose kills land exactly on beats."""
import os
import numpy as np
from .common import probe
from .detect import score
from . import styles, killtype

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

def _anchors(kill_src, kill_out, start_out, end_out, dur, sp=None, slow_len=1.0, tail=True):
    """Piecewise-linear map output time -> source time. slow_len stretches how long the slow-mo lasts."""
    pre_len, post_len = PRE_LEN * slow_len, POST_LEN * slow_len
    pre_v, post_v, tail_v, lead_v = sp or speeds(styles.BALANCED)
    lead = kill_out[0] - start_out
    pre_o = min(pre_len, lead * 0.5)
    pre_s = pre_o * pre_v
    pts = [(start_out, max(0.0, kill_src[0] - pre_s - (lead - pre_o) * lead_v))]
    for i, (s, o) in enumerate(zip(kill_src, kill_out)):
        prev_o, prev_s = pts[-1]
        a_o = min(pre_len, (o - prev_o) * 0.5)
        a_s = min(a_o * pre_v, max(s - prev_s, 0))
        pts += [(o - a_o, max(prev_s, s - a_s)), (o, s)]
        if i + 1 < len(kill_out):
            b_o = min(post_len, (kill_out[i + 1] - o) * 0.6)
            b_s = min(b_o * post_v, (kill_src[i + 1] - s) * 0.6)
            pts.append((o + b_o, s + b_s))
    if not tail:
        return pts
    last_o, last_s = pts[-1]
    pts.append((end_out, max(last_s, min(dur, last_s + (end_out - last_o) * tail_v))))
    return pts

def _rewind(pts, end_out, dur, rev):
    """Continue a shot's anchors (which end on its last kill) with the reverse edit: play on for a moment,
    freeze at the turnaround, then rewind along a speed curve until the cut.
    -> (anchors, info for the renderer and audio)"""
    kill_o, kill_s = pts[-1]
    post = end_out - kill_o
    fwd = min(rev["start"], post * 0.6)
    hold = min(rev["hold"], post * 0.2)
    turn_o = kill_o + fwd
    turn_s = min(dur, kill_s + fwd)
    r0 = turn_o + hold
    back = max(0.05, min(rev["length"], turn_s - pts[0][1]))      # never rewind past the start of the shot
    gamma = 1.0 + rev["snap"] / 100.0 * 3.0
    out = pts + [(turn_o, turn_s)]
    if hold > 1e-3:
        out.append((r0, turn_s))
    n = 14
    for i in range(1, n + 1):
        u = i / n
        out.append((r0 + u * (end_out - r0), turn_s - back * u ** gamma))
    return out, {"turn_o": turn_o, "r0": r0, "r1": end_out, "s_turn": turn_s, "s_end": turn_s - back,
                 "gamma": gamma}

def _clusters(kills):
    out = [[kills[0]]]
    for k in kills[1:]:
        if k["t"] - out[-1][-1]["t"] <= SPLIT:
            out[-1].append(k)
        else:
            out.append([k])
    return out

def build(moms, music, order="Auto", infos=None, start_time=0.0, fx=None, cal=None):
    """cal: kill-type limits from killtype.calibrate (None = defaults). A kill that already has a "type"
    (the demo sets them) keeps it."""
    fx = styles.effective(styles.normalize(fx))
    reverse = fx["mode"] == "reverse"
    rev = styles.rev_fx(fx)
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
    song_end = music.get("end", music["duration"])     # trailing silence is not part of the song
    last_beat = int(np.searchsorted(beats, song_end - 0.2))
    drops = music["drops"]

    def impact(b):
        return float(music["impact"][min(b, len(music["impact"]) - 1)])

    if order == "Chronological":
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
            types = [k.get("type") or killtype.label(k, cal) for k in c]
            # slow-mo is per shot, so it follows the first kill's type
            t0 = styles.type_fx(fx, types[0])
            sp = speeds(dict(fx, slow_amount=t0["slow_amount"]))
            start_o, end_o = float(beats[cursor]), min(float(beats[end]), song_end)
            if reverse:
                anchors, rinfo = _rewind(_anchors(ks, ko, start_o, end_o, dur, sp, t0["slow_len"], tail=False),
                                         end_o, dur, rev)
            else:
                anchors = _anchors(ks, ko, start_o, end_o, dur, sp, t0["slow_len"])
            segs.append({
                "path": m["path"], "start": start_o, "end": end_o,
                "hit_in": impact(cursor), "hit_out": impact(end),   # strength of each transition
                "kills": [{"out": o, "src": s, "drop": b in drops,
                           "impact": impact(b), "type": ty}
                          for o, b, s, ty in zip(ko, kb, ks, types)],
                "anchors": anchors,
            })
            if reverse:
                segs[-1]["rev"] = rinfo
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
