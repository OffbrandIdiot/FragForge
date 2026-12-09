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

TRANSITIONS = [
    ("whip_left", "Whip left", "Fast horizontal smear to the left"),
    ("whip_right", "Whip right", "Fast horizontal smear to the right"),
    ("whip_up", "Whip up", "Fast vertical smear upward"),
    ("whip_down", "Whip down", "Fast vertical smear downward"),
    ("zoom_through", "Zoom through", "Rush into the screen"),
    ("spin", "Spin", "Rotating zoom blur"),
    ("glitch_cut", "Glitch cut", "Digital tearing across the cut"),
    ("flash_cut", "Flash cut", "White flash on the cut"),
    ("pixel_cut", "Pixel cut", "Picture pixelates across the cut"),
    ("blur_dip", "Blur dip", "Soft defocus across the cut"),
    ("dip_black", "Dip to black", "Quick fade through black"),
]

KILL_IDS = [e[0] for e in KILL_FX]
ACCENT_IDS = [e[0] for e in ACCENT_FX]
TRANS_IDS = [e[0] for e in TRANSITIONS]

BALANCED = {
    "kill": ["punch", "shake", "rgb_split", "radial", "flash"],
    "accents": ["plain", "tilt", "glitch", "mono"],
    "accent_mode": "rotate",              # rotate | stack
    "transitions": ["whip_left", "whip_right", "zoom_through"],
    "pushin": True,                       # slow push-in after each kill
    "grade": True,                        # contrast / saturation / vignette
    "drop_boost": True,                   # kills on a drop hit harder
    "slowmo": True,
    "slow_amount": 100,                   # % - 100 is the classic look, 200 is very slow
    "tail_slow": True,                    # slow-mo from the last kill to the cut
    "fast_lead": True,                    # sped-up run-in before each kill
    "kill_offset": 0.20,                  # seconds the kill moment is shifted later than detected
    "trans_len": 0.11,                    # seconds of transition on each side of a cut
}

def _p(**kw):
    d = dict(BALANCED)
    d.update(kw)
    return d

PRESETS = {
    "Balanced": {"intensity": 80, "fx": _p()},
    "High energy": {"intensity": 100, "fx": _p(
        kill=list(KILL_IDS),
        accents=["tilt", "glitch", "mono", "shockwave", "strobe", "invert", "pixelate"],
        transitions=["whip_left", "whip_right", "whip_up", "whip_down", "spin", "glitch_cut",
                     "zoom_through", "flash_cut"],
        trans_len=0.09)},
    "Calm cinematic": {"intensity": 45, "fx": _p(
        kill=["punch", "flash"],
        accents=["plain", "glow", "vignette"],
        transitions=["blur_dip", "dip_black", "zoom_through"],
        drop_boost=False, slow_amount=140, fast_lead=False, kill_offset=0.25, trans_len=0.20)},
    "Glitch": {"intensity": 90, "fx": _p(
        kill=["punch", "shake", "rgb_split", "flash"],
        accents=["glitch", "pixelate", "invert", "strobe"],
        transitions=["glitch_cut", "pixel_cut", "flash_cut", "whip_left"],
        trans_len=0.10)},
    "Clean": {"intensity": 55, "fx": _p(
        kill=["punch", "rgb_split"], accents=["plain"],
        transitions=["whip_left", "whip_right"], drop_boost=False, slow_amount=80)},
    "Chaos": {"intensity": 100, "fx": _p(
        kill=list(KILL_IDS), accents=list(ACCENT_IDS), accent_mode="stack",
        transitions=list(TRANS_IDS), slow_amount=120, trans_len=0.09)},
}
DEFAULT_STYLE = "Balanced"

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
    return out

def matching_preset(intensity, fx):
    """Name of the preset these settings equal, else 'Custom'."""
    fx = normalize(fx)
    for name, p in PRESETS.items():
        if p["intensity"] == intensity and normalize(p["fx"]) == fx:
            return name
    return "Custom"
