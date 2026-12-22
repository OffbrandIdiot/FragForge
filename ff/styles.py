"""Effect, transition and preset definitions shared by the planner, renderer and settings dialog.

An edit's look is one plain dict ("fx") so it can be saved in settings.json:
  kill         effects applied to every kill
  accents      looks that rotate (or stack) per kill; "plain" is a hit with nothing extra
  transitions  cuts, cycled in order; none checked = hard cut
"""

# (id, label, short description)
KILL_FX = [
    ("punch", "Zoom punch", "Quick zoom-in on the kill that settles back"),
    ("shake", "Screen shake", "Camera jolt on impact"),
    ("rgb_split", "RGB split", "Red/blue channels separate for a moment"),
    ("radial", "Radial blur", "Speed lines streaking from the centre"),
    ("flash", "Flash", "Brief white flash (bigger on drops)"),
]

ACCENT_FX = [
    ("plain", "Plain hit", "No extra look - a rest between accents"),
    ("tilt", "Tilt", "Camera rolls and pushes in"),
    ("glitch", "Glitch", "Rows of the picture tear sideways"),
    ("mono", "B&W pop", "Drains the colour right after the kill"),
    ("shockwave", "Shockwave", "A ring ripples out from the centre"),
    ("pixelate", "Pixelate", "Picture breaks into blocks, then resolves"),
    ("invert", "Invert flicker", "Negative-image flicker"),
    ("mirror", "Mirror flip", "The frame flips horizontally for a beat"),
    ("strobe", "Strobe", "Rapid white flashing"),
    ("glow", "Glow", "Bright areas bloom"),
    ("vignette", "Vignette pulse", "Edges darken sharply"),
]

# Cycled in this order, so hard hits and smears alternate.
TRANSITIONS = [
    ("slam", "Slam", "The next shot slams onto the camera and shakes"),
    ("whip_left", "Whip left", "Fast horizontal smear to the left"),
    ("crash_zoom", "Crash zoom", "Dives into the screen and bursts out of the next shot"),
    ("whip_right", "Whip right", "Fast horizontal smear to the right"),
    ("impact_frame", "Impact frame", "Stark black-and-white flash frames, anime style"),
    ("zoom_through", "Zoom through", "Rush into the screen"),
    ("shake_cut", "Shake cut", "Violent camera shake across the cut"),
    ("whip_up", "Whip up", "Fast vertical smear upward"),
    ("slice", "Slice", "The picture is cut into bands that fly apart"),
    ("spin", "Spin", "Rotating zoom blur"),
    ("rgb_burst", "RGB burst", "The colours blow apart and snap back together"),
    ("whip_down", "Whip down", "Fast vertical smear downward"),
    ("stretch_snap", "Stretch snap", "Pulled wide like rubber, then snaps back"),
    ("glitch_cut", "Glitch cut", "Digital tearing across the cut"),
    ("step_zoom", "Step zoom", "Three hard zoom steps into the cut"),
    ("flash_cut", "Flash cut", "White flash on the cut"),
    ("pixel_cut", "Pixel cut", "Picture pixelates across the cut"),
    ("blur_dip", "Blur dip", "Soft defocus across the cut"),
    ("dip_black", "Dip to black", "Quick fade through black"),
]
# how much longer than "transition length" a transition takes to settle after the cut
SETTLE = {"slam": 2.4, "crash_zoom": 1.8, "impact_frame": 1.4, "shake_cut": 2.2, "rgb_burst": 1.6,
          "slice": 1.4, "stretch_snap": 1.8, "step_zoom": 1.6}

KILL_IDS = [e[0] for e in KILL_FX]
ACCENT_IDS = [e[0] for e in ACCENT_FX]
TRANS_IDS = [e[0] for e in TRANSITIONS]

BALANCED = {
    "kill": ["punch", "shake", "rgb_split", "radial", "flash"],
    "accents": ["plain", "tilt", "glitch", "mono"],
    "accent_mode": "rotate",              # rotate | stack
    "transitions": ["slam", "whip_left", "crash_zoom", "whip_right", "zoom_through"],
    "pushin": True,                       # slow push-in after each kill
    "grade": True,                        # contrast / saturation / vignette
    "drop_boost": True,                   # kills on a drop hit harder
    "slowmo": True,
    "slow_amount": 100,                   # % - 100 is the classic look, 200 is very slow
    "tail_slow": True,                    # slow-mo from the last kill to the cut
    "fast_lead": True,                    # sped-up run-in before each kill
    "kill_offset": 0.20,                  # seconds the kill moment is shifted later than detected
    "trans_len": 0.11,                    # seconds of transition on each side of a cut
    "types": {},                          # per kill type (onetap/spray) overrides, see TYPE_DEFAULTS
    "mode": "energy",                     # energy = the high energy edit | reverse = rewind on each kill
    "rev": {},                            # reverse mode settings, see REV_DEFAULTS
}

MODES = ("energy", "reverse")
MODE_NAMES = {"energy": "High energy edit", "reverse": "Reverse edit"}
# Reverse edit: the shot plays normally, and after the last kill it sharply rewinds, then cuts to the next.
#   start   seconds after the kill (output time) until the rewind begins
#   length  seconds of footage that play backwards
#   snap    0 = even rewind, 100 = starts slow and whips back at the end
#   hold    seconds frozen at the turnaround
REV_DEFAULTS = {"start": 0.15, "length": 0.5, "snap": 40.0, "hold": 0.04}
REV_LIMITS = {"start": (0.0, 0.35), "length": (0.1, 1.0), "snap": (0.0, 100.0),
              "hold": (0.0, 0.15)}

def rev_fx(fx):
    r = dict(REV_DEFAULTS, **(fx.get("rev") or {}))
    return {k: float(min(REV_LIMITS[k][1], max(REV_LIMITS[k][0], r[k]))) for k in REV_DEFAULTS}

def effective(fx):
    """The settings a render really uses: reverse mode has its own timing, so the slow-mo and run-in
    options of the high energy look are switched off."""
    if fx.get("mode") == "reverse":
        return dict(fx, slowmo=False, tail_slow=False, fast_lead=False, pushin=False)
    return fx

TYPE_IDS = ("onetap", "spray")
# None = same as the style's own setting. offset: effect starts this many seconds later (negative = earlier);
# length / strength / slow_len are multipliers; slow_amount is a % like the style's own.
TYPE_DEFAULTS = {"kill": None, "accents": None, "offset": 0.0, "length": 1.0, "strength": 1.0,
                 "slow_amount": None, "slow_len": 1.0}

def type_fx(fx, tid):
    """The effect settings for one kill type, with everything it doesn't override taken from the style."""
    t = dict(TYPE_DEFAULTS, **(fx.get("types", {}).get(tid) or {}))
    t["kill"] = set(fx["kill"] if t["kill"] is None else t["kill"])
    t["accents"] = list(fx["accents"] if t["accents"] is None else t["accents"])
    if t["slow_amount"] is None:
        t["slow_amount"] = fx["slow_amount"]
    return t

def _clean_types(types):
    out = {}
    for tid in TYPE_IDS:
        src = types.get(tid) if isinstance(types, dict) else None
        if not isinstance(src, dict):
            continue
        t = {}
        for key, ids in (("kill", KILL_IDS), ("accents", ACCENT_IDS)):
            if isinstance(src.get(key), list):
                t[key] = [i for i in ids if i in src[key]]
        for key, lo, hi in (("offset", -0.4, 0.6), ("length", 0.4, 2.5), ("strength", 0.0, 2.0),
                            ("slow_len", 0.4, 2.5)):
            v = src.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                t[key] = float(min(hi, max(lo, v)))
        v = src.get("slow_amount")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            t["slow_amount"] = int(min(200, max(0, v)))
        out[tid] = t
    return out

def _p(**kw):
    d = dict(BALANCED)
    d.update(kw)
    return d

PRESETS = {
    "Balanced": {"intensity": 80, "fx": _p()},
    "High energy": {"intensity": 100, "fx": _p(
        kill=list(KILL_IDS),
        accents=["tilt", "glitch", "mono", "shockwave", "strobe", "invert", "pixelate"],
        transitions=["slam", "whip_left", "crash_zoom", "whip_right", "impact_frame", "shake_cut", "whip_up",
                     "slice", "spin", "rgb_burst", "whip_down", "stretch_snap", "step_zoom"],
        trans_len=0.09)},
    "Calm cinematic": {"intensity": 45, "fx": _p(
        kill=["punch", "flash"],
        accents=["plain", "glow", "vignette"],
        transitions=["blur_dip", "dip_black", "zoom_through"],
        drop_boost=False, slow_amount=140, fast_lead=False, kill_offset=0.25, trans_len=0.20)},
    "Glitch": {"intensity": 90, "fx": _p(
        kill=["punch", "shake", "rgb_split", "flash"],
        accents=["glitch", "pixelate", "invert", "strobe"],
        transitions=["glitch_cut", "rgb_burst", "slice", "pixel_cut", "impact_frame"],
        trans_len=0.10)},
    "Clean": {"intensity": 55, "fx": _p(
        kill=["punch", "rgb_split"], accents=["plain"],
        transitions=["whip_left", "whip_right"], drop_boost=False, slow_amount=80)},
    "Chaos": {"intensity": 100, "fx": _p(
        kill=list(KILL_IDS), accents=list(ACCENT_IDS), accent_mode="stack",
        transitions=list(TRANS_IDS), slow_amount=120, trans_len=0.09)},
}
DEFAULT_STYLE = "Balanced"
REVERSE_FX = _p(mode="reverse", kill=["punch", "rgb_split"], accents=["plain"], transitions=["glitch_cut"],
                pushin=False, drop_boost=False, slowmo=False, tail_slow=False, fast_lead=False, trans_len=0.12)

def normalize(fx):
    """Fill gaps and drop unknown ids so old or hand-edited settings never break a render."""
    out = dict(BALANCED)
    fx = fx if isinstance(fx, dict) else {}
    for key, default in BALANCED.items():
        v = fx.get(key, default)
        if isinstance(default, bool):
            ok = isinstance(v, bool)
        elif isinstance(default, (int, float)):
            ok = isinstance(v, (int, float)) and not isinstance(v, bool)
        else:
            ok = isinstance(v, type(default))
        if ok:
            out[key] = v
    for key, ids in (("kill", KILL_IDS), ("accents", ACCENT_IDS), ("transitions", TRANS_IDS)):
        out[key] = [i for i in ids if i in out[key]]        # canonical order, known ids only
    if out["accent_mode"] not in ("rotate", "stack"):
        out["accent_mode"] = "rotate"
    out["slow_amount"] = int(min(200, max(0, out["slow_amount"])))
    out["kill_offset"] = float(min(1.0, max(-0.5, out["kill_offset"])))
    out["trans_len"] = float(min(0.4, max(0.04, out["trans_len"])))
    out["types"] = _clean_types(fx.get("types"))
    if out["mode"] not in MODES:
        out["mode"] = "energy"
    out["rev"] = {k: v for k, v in rev_fx(fx).items() if (fx.get("rev") or {}).get(k) is not None}
    return out

def matching_preset(intensity, fx):
    """Name of the preset these settings equal, else 'Custom'."""
    fx = dict(normalize(fx), types={}, rev={}, mode="energy")   # these aren't part of a style preset
    for name, p in PRESETS.items():
        if p["intensity"] == intensity and normalize(p["fx"]) == fx:
            return name
    return "Custom"
