"""GPU renderer: automatic FFmpeg hardware decode/encode with software fallbacks."""
import queue, shutil, subprocess, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import moderngl
import numpy as np
from .common import tool, popen, run, probe, read_exact, prefer_hw_decode, meta_args, TEMP
from . import audio, gpus, styles
from .plan import src_time

FPS = 60
SIZES = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080), "4:3": (1440, 1080)}

VERT = """
#version 330
in vec2 pos;
void main() { gl_Position = vec4(pos, 0.0, 1.0); }
"""

FRAG = """
#version 330
uniform sampler2D y0, c0, y1, c1, rgb;
uniform bool useRgb;
uniform float blend, zoom, angle, radial, whip, split, glitch, mono, flash, fade, k, time;
uniform float shock, shockr, pixel, invert, mirror, glow, vig, blur, dip, grade, slices, ink, px;
uniform vec2 res, cover, offset, whipdir, stretch;
out vec4 color;

vec3 yuv(sampler2D ty, sampler2D tc, vec2 uv) {
    float y = 1.164 * (texture(ty, uv).r - 0.0627);
    vec2 c = texture(tc, uv).rg - 0.502;
    return vec3(y + 1.793 * c.y, y - 0.213 * c.x - 0.533 * c.y, y + 2.112 * c.x);
}
vec3 fetch(vec2 p) {
    // p: output position in 0..1, mirrored at the edges
    p = 1.0 - abs(1.0 - mod(p, 2.0));
    vec2 uv = 0.5 + (p - 0.5) * cover;
    if (useRgb) return texture(rgb, uv).bgr;
    vec3 a = yuv(y0, c0, uv);
    return blend > 0.0 ? mix(a, yuv(y1, c1, uv), blend) : a;
}
vec3 shot(vec2 p) {
    vec3 col = fetch(p);
    if (split > 0.5) {
        col.r = fetch(p - vec2(split / res.x, 0.0)).r;
        col.b = fetch(p + vec2(split / res.x, 0.0)).b;
    }
    return col;
}
void main() {
    vec2 p = gl_FragCoord.xy / res;
    vec2 d = (p - 0.5) * res;
    float s = sin(angle), c = cos(angle);
    d = mat2(c, s, -s, c) * d / zoom / stretch;
    vec2 q = d / res + 0.5 + offset / res;
    if (glitch > 0.01) {
        float row = floor(p.y * 24.0);
        float n = fract(sin(row * 91.7 + floor(time * 30.0) * 13.1) * 43758.5);
        if (n > 0.65) q.x += (n - 0.82) * 0.25 * glitch;
    }
    if (abs(slices) > 0.001) {      // bands of the picture slide in opposite directions
        float band = floor(p.y * 7.0);
        q.x += slices * (mod(band, 2.0) < 0.5 ? 1.0 : -1.0) * (0.6 + 0.4 * fract(sin(band * 37.3) * 917.0));
    }
    if (pixel > 1.5) {
        vec2 cell = vec2(pixel) / res;
        q = (floor(q / cell) + 0.5) * cell;
    }
    if (mirror > 0.5) q.x = 1.0 - q.x;
    if (shock > 0.001) {
        vec2 cc = (q - 0.5) * vec2(res.x / res.y, 1.0);
        float ring = exp(-pow((length(cc) - shockr) * 7.0, 2.0));
        q += normalize(cc + 1e-5) * vec2(res.y / res.x, 1.0) * ring * shock * 0.11;
    }
    vec3 col = shot(q);
    if (radial > 0.004) {
        for (int i = 1; i < 10; i++) col += fetch(0.5 + (q - 0.5) * (1.0 - radial * float(i) / 9.0));
        col /= 10.0;
    }
    if (abs(whip) > 0.02) {
        for (int i = 1; i < 12; i++) col += fetch(q + whipdir * (whip * 0.16 * (float(i) / 11.0 - 0.5)));
        col /= 12.0;
    }
    if (blur > 0.5) {
        vec3 b = col;
        for (int i = 0; i < 8; i++) {
            float a = 0.7854 * float(i);
            vec2 dir = vec2(cos(a), sin(a)) / res;
            b += fetch(q + dir * blur) + fetch(q + dir * blur * 0.5);
        }
        col = b / 17.0;
    }
    if (glow > 0.01) {
        vec3 b = vec3(0.0);
        for (int i = 0; i < 8; i++) {
            float a = 0.7854 * float(i);
            b += max(fetch(q + vec2(cos(a), sin(a)) * 14.0 * px / res) - 0.55, 0.0);
        }
        col += b / 8.0 * glow * 2.0 + col * glow * 0.12;
    }
    col = clamp(col, 0.0, 1.0);
    float gk = k * grade;
    col = mix(col, col * col * (3.0 - 2.0 * col), 0.28 * gk);
    float g = dot(col, vec3(0.2126, 0.7152, 0.0722));
    col = mix(vec3(g), col, 1.0 + 0.25 * gk - mono);
    float r = length((p - 0.5) * 2.0) / 1.414;
    col *= 1.0 - 0.45 * gk * pow(clamp(r - 0.35, 0.0, 1.0), 1.5);
    col *= 1.0 - vig * pow(clamp(r - 0.15, 0.0, 1.0), 1.2);
    if (ink > 0.001)                // high-contrast black and white, like an anime impact frame
        col = mix(col, vec3(smoothstep(0.42, 0.58, dot(col, vec3(0.2126, 0.7152, 0.0722)))), ink);
    col = mix(col, 1.0 - col, invert);
    col = mix(col, vec3(1.0), flash) * fade * (1.0 - dip);
    color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

# RGB -> NV12 (BT.709, limited range) on the GPU: 1.5 bytes/pixel come back instead of 4, and the
# encoder gets its native format. Chroma is the 2x2 average (bilinear sample on the texel corner).
YUV_FRAG = """
#version 330
uniform sampler2D src;
uniform vec2 res;
uniform bool chroma;
out vec4 color;
void main() {
    vec3 c = texture(src, gl_FragCoord.xy / res).rgb;
    float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
    if (!chroma) {
        color = vec4(16.0 / 255.0 + y * 219.0 / 255.0, 0.0, 0.0, 1.0);
    } else {
        float u = (c.b - y) / 1.8556, v = (c.r - y) / 1.5748;
        color = vec4(128.0 / 255.0 + u * 224.0 / 255.0, 128.0 / 255.0 + v * 224.0 / 255.0, 0.0, 1.0);
    }
}
"""

class GPU:
    def __init__(self, w, h):
        try:
            self.ctx = moderngl.create_standalone_context(require=330)
        except Exception:
            self.ctx = moderngl.create_standalone_context(require=330, backend="egl")
        self.name = self.ctx.info["GL_RENDERER"]
        self.w, self.h = w, h
        self.prog = self.ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        quad = self.ctx.buffer(np.float32([-1, -1, 1, -1, -1, 1, 1, 1]).tobytes())
        self.vao = self.ctx.vertex_array(self.prog, [(quad, "2f", "pos")])
        self.scene = self.ctx.texture((w, h), 4)
        self.scene.repeat_x = self.scene.repeat_y = False
        self.fbo = self.ctx.framebuffer(self.scene)
        self.fbo.use()
        self.yuv = self.ctx.program(vertex_shader=VERT, fragment_shader=YUV_FRAG)
        self.yuv_vao = self.ctx.vertex_array(self.yuv, [(quad, "2f", "pos")])
        self.yuv["src"].value = 5
        self.y_fbo = self.ctx.simple_framebuffer((w, h), components=1)
        self.uv_fbo = self.ctx.simple_framebuffer((w // 2, h // 2), components=2)
        for i, n in enumerate(("y0", "c0", "y1", "c1", "rgb")):
            self.prog[n].value = i
        self.prog["res"].value = (w, h)
        self.tex = {}
        # read back through a ring of buffers so the GPU never sits waiting
        self.ring = [self.ctx.buffer(reserve=w * h * 3 // 2) for _ in range(3)]
        self.pending = []
        self.n = 0

    def _upload(self, unit, size, comps, data):
        key = (unit, size, comps)
        t = self.tex.get(key)
        if t is None:
            t = self.tex[key] = self.ctx.texture(size, comps, alignment=1)
            t.repeat_x = t.repeat_y = False
        t.write(data, alignment=1)
        t.use(unit)

    def nv12(self, slot, frame, w, h):
        view = memoryview(frame)
        self._upload(slot * 2, (w, h), 1, view[:w * h])
        self._upload(slot * 2 + 1, (w // 2, h // 2), 2, view[w * h:])

    def draw_scene(self, uniforms):
        for name, v in uniforms.items():
            if name in self.prog:
                self.prog[name].value = v
        self.fbo.use()
        self.vao.render(moderngl.TRIANGLE_STRIP)

    def scene_rgb(self):
        """The finished picture as an (h, w, 3) RGB array - used for previews."""
        return np.frombuffer(self.scene.read(), np.uint8).reshape(self.h, self.w, 4)[:, :, :3]

    def draw(self, uniforms):
        self.draw_scene(uniforms)
        self.scene.use(5)
        buf = self.ring[self.n % 3]
        self.n += 1
        w, h = self.w, self.h
        self.yuv["res"].value = (w, h)
        self.yuv["chroma"].value = False
        self.y_fbo.use()
        self.yuv_vao.render(moderngl.TRIANGLE_STRIP)
        self.y_fbo.read_into(buf, components=1, alignment=1)
        self.yuv["res"].value = (w // 2, h // 2)
        self.yuv["chroma"].value = True
        self.uv_fbo.use()
        self.yuv_vao.render(moderngl.TRIANGLE_STRIP)
        self.uv_fbo.read_into(buf, components=2, alignment=1, write_offset=w * h)
        self.pending.append(buf)

    def pop(self, keep=2):
        while len(self.pending) > keep:
            yield self.pending.pop(0).read()

    def release(self):
        self.ctx.release()

class Source:
    """Decodes one shot on a background thread (NVDEC when available)."""
    def __init__(self, path, start, end, fps, w, h, hw=True):
        self.start, self.fps, self.path, self.hw = start, fps, path, hw
        self.size = w * h * 3 // 2
        self.count = int((end - start) * fps) + 4
        self.q = queue.Queue(maxsize=12)
        self.dead = False
        self.p = None
        self.primed = False
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()     # decoding begins now, so a shot can be opened before it is needed

    def _prime(self):
        self.primed = True
        self.i, self.cur = 0, self.q.get()
        if self.cur is None:
            raise ValueError(f"Could not decode {Path(self.path).name}")
        self._seen()
        self.nxt = self.q.get()

    def _pump(self):
        # FFmpeg chooses the best hardware decoder available for this codec/GPU.
        # If that path cannot decode the clip, retry with the original software path.
        for hw in ((["-hwaccel", "auto"], []) if self.hw else ([],)):
            self.p = popen([tool("ffmpeg"), "-v", "error", *hw, "-ss", f"{self.start:.4f}", "-i", str(self.path),
                            "-an", "-vf", f"fps={self.fps:.5f},scale=trunc(iw/2)*2:trunc(ih/2)*2:out_range=tv",
                            "-frames:v", str(self.count), "-pix_fmt", "nv12", "-f", "rawvideo", "-"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            got = 0
            while not self.dead:
                b = read_exact(self.p.stdout, self.size)
                if b is None:
                    break
                got += 1
                self._put(b)
            self.p.kill()
            self.p.wait()
            if got or self.dead:
                break
        self._put(None)

    def _put(self, item):
        while not self.dead:
            try:
                return self.q.put(item, timeout=0.1)
            except queue.Full:
                pass

    def get(self, t, blend):
        """-> (frame, next frame or None, mix amount)"""
        if not self.primed:
            self._prime()
        pos = max(0.0, (t - self.start) * self.fps)
        while int(pos) > self.i and self.nxt is not None:
            self.cur, self.nxt = self.nxt, self.q.get()
            self.i += 1
            self._seen()
        frac = min(max(pos - self.i, 0.0), 1.0)
        if self.nxt is None:
            return self.cur, None, 0.0
        if blend and 0.08 < frac < 0.92:
            return self.cur, self.nxt, frac
        return (self.nxt if frac >= 0.5 else self.cur), None, 0.0

    def _seen(self):
        """Called for every frame the shot steps through (RewindSource keeps some of them)."""

    def close(self):
        self.dead = True
        if self.p:
            self.p.kill()
        self.thread.join(timeout=5)

class RewindSource(Source):
    """A shot that can play backwards: frames from keep_from on are remembered as they go by, and a time
    earlier than the furthest one reached is answered from that memory (the reverse edit's rewind)."""
    def __init__(self, path, start, end, fps, w, h, hw=True, keep_from=0.0):
        self.hist, self.keep_idx, self.top = {}, max(0, int((keep_from - start) * fps) - 1), -1.0
        super().__init__(path, start, end, fps, w, h, hw)

    def _seen(self):
        if self.i >= self.keep_idx and self.cur is not None:
            self.hist[self.i] = self.cur

    def get(self, t, blend):
        if t >= self.top - 1e-9:
            self.top = t
            return super().get(t, blend)
        idx = int(max(0.0, t - self.start) * self.fps)
        if idx not in self.hist and self.hist:
            idx = min(self.hist, key=lambda k: abs(k - idx))
        return self.hist.get(idx, self.cur), None, 0.0

def rife_tool():
    return tool("rife-ncnn-vulkan")

class Rife:
    """AI in-between frames (4x) for the slow-motion part of a low-FPS shot."""
    pool = ThreadPoolExecutor(3)     # decodes upcoming frames while the GPU draws the current one

    def __init__(self, path, t0, t1, fps, tmp, hw=False):
        self.t0, self.t1, self.fps, self.files, self.ahead = t0, t1, fps, [], {}
        d = Path(tempfile.mkdtemp(dir=tmp))
        (d / "in").mkdir()
        (d / "out").mkdir()
        run([tool("ffmpeg"), "-v", "error", *(["-hwaccel", "auto"] if hw else []), "-ss", f"{t0:.4f}", "-i", str(path),
             "-t", f"{t1 - t0:.4f}", "-an", "-vf", f"fps={fps:.5f}", "-compression_level", "1",
             str(d / "in" / "%08d.png")])
        n = len(list((d / "in").iterdir()))
        if n < 2:
            return
        exe = rife_tool()
        pick = ["-g", str(gpus.CURRENT["vk"])] if gpus.CURRENT else []       # the card chosen in settings
        run([exe, "-i", str(d / "in"), "-o", str(d / "out"), "-n", str(n * 4), "-j", "4:4:4", *pick,
             "-m", str(Path(exe).parent / "rife-v4.6"), "-f", "%08d.jpg"])
        self.files = sorted((d / "out").iterdir())

    def get(self, t):
        if not self.files or not self.t0 <= t < self.t1:
            return None
        i = min(len(self.files) - 1, int(round((t - self.t0) * self.fps * 4)))
        for j in range(i, min(len(self.files), i + 6)):
            if j not in self.ahead:
                self.ahead[j] = self.pool.submit(self._load, self.files[j])
        for j in [j for j in self.ahead if j < i]:
            del self.ahead[j]
        return self.ahead[i].result()

    @staticmethod
    def _load(f):
        return cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)

def encoder(sel=None):
    """Pick the first hardware H.264 encoder that actually works, else use x264. With a card chosen in
    settings, that card's encoder is tried first (and only that NVIDIA card is used for NVENC)."""
    nv = ["-gpu", str(sel["nv"])] if sel and sel["vendor"] == "nvidia" else []
    candidates = {
        "nvidia": ("NVIDIA NVENC", ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19", "-b:v", "0", *nv]),
        "amd": ("AMD AMF", ["-c:v", "h264_amf", "-quality", "balanced", "-rc", "cqp", "-qp_i", "19", "-qp_p", "19"]),
        "intel": ("Intel Quick Sync", ["-c:v", "h264_qsv", "-preset", "faster", "-global_quality", "19"]),
    }
    order = ["nvidia", "amd", "intel"]
    if sel and sel["vendor"] in order:
        order.remove(sel["vendor"])
        order.insert(0, sel["vendor"])
    candidates = [candidates[v] for v in order]
    for name, args in candidates:
        r = run([tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=s=640x360:d=0.1,format=bgra",
                 *args, "-frames:v", "1", "-f", "null", "-"])
        if r.returncode == 0:
            return name, args
    return "CPU (x264)", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]

class Effects:
    """Per-frame shader settings from the chosen kill effects, accent looks and transitions."""
    def __init__(self, plan, w, h, k, fx=None, px=None):
        """px: size of one "effect pixel". Shake, RGB split, blur... are written for 1080p and scale with it."""
        self.plan, self.w, self.h, self.k = plan, w, h, k
        self.px = min(w, h) / 1080 if px is None else px
        self.fx = fx = styles.effective(styles.normalize(fx))
        self.kill, self.accents, self.trans = set(fx["kill"]), fx["accents"], fx["transitions"]
        n = 0
        self.style = []
        for sg in plan["segments"]:
            self.style.append(n)
            n += len(sg["kills"])

    def _accents(self, n, accents):
        if not accents:
            return ()
        return accents if self.fx["accent_mode"] == "stack" else (accents[n % len(accents)],)

    def at(self, t, si):
        k, fx, seg, px = self.k, self.fx, self.plan["segments"][si], self.px
        u = dict(zoom=1.0, angle=0.0, radial=0.0, whip=0.0, split=0.0, glitch=0.0, mono=0.0, flash=0.0,
                 shock=0.0, shockr=0.0, pixel=0.0, invert=0.0, mirror=0.0, glow=0.0, vig=0.0, blur=0.0,
                 dip=0.0, slices=0.0, ink=0.0, grade=1.0 if fx["grade"] else 0.0)
        whipdir, stretch = (1.0, 0.0), (1.0, 1.0)
        shake = 0.0
        ex = lambda d, rate: float(np.exp(-d * rate))
        for i, kill in enumerate(seg["kills"]):
            tf = styles.type_fx(fx, kill.get("type"))       # this kind of kill's own look and timing
            kfx = tf["kill"]
            d = t - kill["out"] - tf["offset"]
            n = self.style[si] + i
            big = 1.6 if kill["drop"] and fx["drop_boost"] else 1.0
            p = k * kill["impact"] * tf["strength"]   # soft parts of the song hit softer
            if d < 0:   # creep in before the shot
                if d > -0.14 and fx["pushin"]:
                    u["zoom"] += 0.05 * p * (1 + d / 0.14)
                continue
            d /= tf["length"]       # longer length = the effect plays out more slowly
            hit = ex(d, 10) * p * big
            if fx["pushin"]:
                u["zoom"] += 0.07 * k * min(d, 0.6)
            if "punch" in kfx:
                u["zoom"] += 0.16 * hit
            if "radial" in kfx:
                u["radial"] += 0.12 * ex(d, 16) * p * big
            if "rgb_split" in kfx:
                u["split"] += 14 * hit
            if "shake" in kfx:
                shake += 24 * hit
            if "flash" in kfx:
                u["flash"] += (0.8 if kill["drop"] and fx["drop_boost"] else 0.18) * p * ex(d, 18)
            for a in self._accents(n, tf["accents"]):
                if a == "tilt":
                    u["angle"] += 0.07 * ex(d, 6) * p * (1 if self.style[si] % 8 < 4 else -1)
                    u["zoom"] += 0.08 * ex(d, 6) * p
                elif a == "glitch":
                    u["glitch"] += p * max(0.0, 1 - d / 0.18)
                    u["split"] += 18 * hit
                elif a == "mono":
                    u["mono"] = max(u["mono"], 0.9 * p * max(0.0, 1 - d / 0.5))
                    u["flash"] += 0.35 * hit
                elif a == "shockwave":
                    u["shock"] = max(u["shock"], p * ex(d, 4))
                    u["shockr"] = d * 1.6
                elif a == "pixelate" and d < 0.22:
                    u["pixel"] = max(u["pixel"], 1.0 + 30 * p * (1 - d / 0.22) ** 2)
                elif a == "invert" and (d < 0.05 or 0.09 < d < 0.13):
                    u["invert"] = max(u["invert"], min(1.0, 1.2 * p))
                elif a == "mirror" and d < 0.1 and p > 0.25:
                    u["mirror"] = 1.0
                elif a == "strobe" and d < 0.3 and int(t * 60) % 2 == 0:
                    u["flash"] += 0.55 * p
                elif a == "glow":
                    u["glow"] += 1.2 * p * ex(d, 4)
                elif a == "vignette":
                    u["vig"] += 0.9 * p * ex(d, 4)
        # transition across every cut; the same kind is used on both sides of it
        w, edge, kind, p = 0.0, 0.0, None, 0.0
        last = len(self.plan["segments"]) - 1
        if self.trans:
            L = fx["trans_len"]
            entry = self.trans[(si - 1) % len(self.trans)]
            # punchy transitions land hard and take a little longer to settle after the cut
            settle = min(L * styles.SETTLE.get(entry, 1.0), max(L, (seg["end"] - seg["start"]) * 0.4))
            if t - seg["start"] < settle and si:
                w, edge, p, kind = 1 - (t - seg["start"]) / settle, -1, k * seg["hit_in"], entry
            elif seg["end"] - t < L and si < last:
                w, edge, p = 1 - (seg["end"] - t) / L, 1, k * seg["hit_out"]
                kind = self.trans[si % len(self.trans)]
        dx = shake * px * float(np.sin(t * 97))
        dy = shake * px * float(np.cos(t * 131))
        if kind:
            ww, out = w * w, edge > 0        # out: still on the shot before the cut
            if kind in ("whip_left", "whip_right"):
                direction = 1 if kind == "whip_left" else -1
                u["whip"] = w * p * direction * 2
                dx += edge * direction * ww * self.w * 0.3 * p
                u["zoom"] += 0.1 * w * p
            elif kind in ("whip_up", "whip_down"):
                direction = 1 if kind == "whip_up" else -1
                whipdir = (0.0, 1.0)
                u["whip"] = w * p * direction * 2
                dy += edge * direction * ww * self.h * 0.3 * p
                u["zoom"] += 0.1 * w * p
            elif kind == "zoom_through":
                u["radial"] += 0.35 * w * p
                u["zoom"] += 0.35 * ww * p
            elif kind == "spin":
                u["angle"] += -edge * 0.9 * ww * p
                u["zoom"] += 0.25 * w * p
                u["radial"] += 0.15 * w * p
            elif kind == "glitch_cut":
                u["glitch"] += 1.4 * w * p
                u["split"] += 22 * w * p
                dx += 0.03 * self.w * w * p * float(np.sin(t * 211))
            elif kind == "flash_cut":
                u["flash"] += 0.9 * ww * p
                u["zoom"] += 0.12 * w * p
            elif kind == "pixel_cut":
                u["pixel"] = max(u["pixel"], 1.0 + 55 * ww * p)
            elif kind == "blur_dip":
                u["blur"] += 36 * ww * p
                u["zoom"] += 0.06 * w * p
                u["flash"] += 0.12 * w * p
            elif kind == "dip_black":
                u["dip"] += min(0.95, 0.95 * ww * p)
            elif kind == "slam":            # a small wind-up, then the next shot lands on the camera
                if out:
                    u["zoom"] -= 0.12 * ww * p
                else:
                    u["zoom"] += 0.85 * w * ww * p
                    u["radial"] += 0.22 * ww * p
                    u["flash"] += 0.25 * ww * w * p
                    shake2 = 46 * ww * p
                    shake += shake2
                    dx += shake2 * px * float(np.sin(t * 97))
                    dy += shake2 * px * float(np.cos(t * 131))
            elif kind == "crash_zoom":      # dives into this shot, comes out of the next one
                u["zoom"] += (1.7 if out else -0.42) * (w * ww if out else ww) * p
                u["radial"] += 0.34 * ww * p
            elif kind == "impact_frame":
                if w > (0.45 if out else 0.6) and p > 0.1:
                    u["ink"] = min(1.0, 0.55 + 0.6 * p)
                    u["invert"] = 1.0 if out else 0.0
                u["zoom"] += (0.10 if out else 0.30) * ww * p
            elif kind == "shake_cut":
                shake2 = 85 * w * p
                shake += shake2
                dx += shake2 * px * float(np.sin(t * 113))
                dy += shake2 * px * float(np.cos(t * 149))
                u["angle"] += 0.07 * w * p * float(np.sin(t * 83))
                u["split"] += 12 * w * p
            elif kind == "rgb_burst":
                u["split"] += 110 * ww * p
                u["zoom"] += 0.22 * ww * p
                u["flash"] += 0.25 * ww * ww * p
            elif kind == "slice":
                u["slices"] = edge * 0.75 * ww * p
                u["whip"] = 0.3 * w * p
            elif kind == "stretch_snap":    # pulled wide out of one shot, snaps back tall in the next
                s = 1 + 2.4 * w * ww * p
                stretch = (s, 1.0) if out else (1.0, s)
                whipdir = (1.0, 0.0) if out else (0.0, 1.0)
                u["whip"] = 0.9 * w * p
            elif kind == "step_zoom":       # three hard zoom steps into the cut, then a snap back
                u["zoom"] += (0.24 * np.ceil(w * 3) if out else 0.35 * w * ww) * p
                u["split"] += 16 * w * p
        u["zoom"] = max(0.3, u["zoom"] + shake / 1080 * 2.2)
        for name in ("split", "blur"):
            u[name] *= px
        if u["pixel"]:
            u["pixel"] = 1.0 + (u["pixel"] - 1.0) * px
        u["flash"] = min(u["flash"], 0.85)
        u["offset"], u["whipdir"], u["stretch"], u["px"] = (dx, dy), whipdir, stretch, px
        u["time"] = float(t)
        return {n: v if isinstance(v, tuple) else float(v) for n, v in u.items()}

class Previewer:
    """Renders short looping previews of one effect on a sample picture, using the real shader."""
    def __init__(self, a_bgr, b_bgr=None, size=(224, 126)):
        self.w, self.h = size
        self.gpu = GPU(self.w, self.h)
        fit = lambda im: cv2.resize(im, size, interpolation=cv2.INTER_AREA)
        self.a = fit(a_bgr)
        self.b = fit(b_bgr if b_bgr is not None else cv2.flip(a_bgr, 1))

    def close(self):
        self.gpu.release()

    def frames(self, kind, ident):
        """-> (list of RGB arrays, display fps). kind: kill | accent | transition | look"""
        fx = dict(styles.BALANCED, kill=[], accents=["plain"], transitions=[], pushin=False, grade=False,
                  drop_boost=False, trans_len=0.14, accent_mode="rotate")
        if kind == "kill":
            fx["kill"] = [ident]
        elif kind == "accent":
            fx["accents"] = [ident]
        elif kind == "transition":
            fx["transitions"] = [ident]
        elif ident == "pushin":
            fx["pushin"] = True
        seg = lambda s, e, kills: {"start": s, "end": e, "hit_in": 1.0, "hit_out": 1.0, "kills": kills}
        if kind == "transition":
            cut = 1.0
            plan = {"segments": [seg(0.0, cut, []), seg(cut, 2 * cut, [])]}
            first = cut - fx["trans_len"] - 0.05
            span = fx["trans_len"] * (1 + styles.SETTLE.get(ident, 1.0)) + 0.1
            times = [(t, int(t >= cut)) for t in (first + i / 60 for i in range(int(span * 60) + 1))]
            fps = 15
        elif kind == "look" and ident == "grade":
            plan = {"segments": [seg(0.0, 1.0, [])]}
            times = [(0.0, 0)] * 4 + [(0.0, 1)] * 4
            fps = 2
        else:
            plan = {"segments": [seg(0.0, 1.5, [{"out": 0.15, "src": 0.0, "drop": False, "impact": 1.0}])]}
            span = 1.2 if ident in ("pushin", "strobe", "mono") else 0.7
            times = [(0.0 + i / 40, 0) for i in range(int(span * 40) + 1)]
            fps = 10
        fxs = Effects(plan, self.w, self.h, 1.0, fx, px=0.35)     # exaggerated: the picture is tiny
        out, shown = [], None
        for t, which in times:
            if kind == "look" and ident == "grade":
                fxs.fx = dict(fxs.fx, grade=bool(which))
            img = self.b if (which == 1 and kind == "transition") else self.a
            if img is not shown:
                self.gpu._upload(4, (self.w, self.h), 3, img.tobytes())
                shown = img
            self.gpu.draw_scene({**fxs.at(t, 0 if kind != "transition" else which), "useRgb": True,
                                 "blend": 0.0, "cover": (1.0, 1.0), "k": 1.0, "fade": 1.0})
            out.append(self.gpu.scene_rgb().copy())
        return out, fps

def _rife_windows(seg, fps, tmp, hw=False):
    spans = []
    for kl in seg["kills"]:
        a, b = max(0.0, kl["src"] - 0.15), max(kl["src"] + 0.15, seg["anchors"][-1][1] + 0.03)
        b = min(b, kl["src"] + 0.45)
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(b, spans[-1][1])
        else:
            spans.append([a, b])
    return [Rife(seg["path"], a, b, fps, tmp, hw) for a, b in spans]

def render(plan, music_path, out_path, cfg, progress=lambda f: None, log=lambda s: None,
           cancel=lambda: False, scale=1.0, metadata=None):
    sel = gpus.CURRENT = gpus.choose(cfg)
    w, h = (int(v * scale) // 2 * 2 for v in SIZES[cfg["ratio"]])
    k = cfg["intensity"] / 100.0
    fx = styles.effective(styles.normalize(cfg.get("fx")))
    segs = plan["segments"]
    paths = list(dict.fromkeys(s["path"] for s in segs))      # each file once, not once per shot
    with ThreadPoolExecutor(min(8, len(paths) or 1)) as ex:
        infos = dict(zip(paths, ex.map(probe, paths)))
    tmp = Path(tempfile.mkdtemp(prefix="render_", dir=TEMP))
    enc = gpu = writer = pool = errlog = None
    frames = queue.Queue(maxsize=16)
    ahead = {}
    finished = False
    try:
        log("Mixing audio...")
        wav = tmp / "mix.wav"
        audio.mix(plan, music_path, cfg, wav, log)
        gpus.set_windows_preference(sel)
        gpu = GPU(w, h)
        enc_name, enc_args = encoder(sel)
        log(f"Effects on: {gpu.name} | decoder: FFmpeg auto (GPU when supported) | encoder: {enc_name}")
        if sel:
            log(f"Graphics card chosen: {sel['name']}" +
                ("" if sel["name"].split()[-1] in gpu.name else
                 "  (encoding and frame generation use it; the effects drawing is on the card Windows gave "
                 "FragForge - set that in Windows Settings > Display > Graphics)"))
        errlog = open(tmp / "enc.log", "wb")
        enc = popen([tool("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "nv12",
                     "-color_range", "tv", "-colorspace", "bt709",
                     "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-i", str(wav), *enc_args,
                     "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                     "-color_range", "tv", "-c:a", "aac", "-b:a", "256k", "-shortest", *meta_args(metadata),
                     str(out_path)], stdin=subprocess.PIPE, stderr=errlog)
        broken = []

        def write():
            while (b := frames.get()) is not None:
                try:
                    if not broken:
                        enc.stdin.write(b)
                except OSError as e:
                    broken.append(e)

        writer = threading.Thread(target=write, daemon=True)
        writer.start()

        # prepare AI frames for upcoming shots while the current one renders
        pool = ThreadPoolExecutor(3)
        jobs = {}

        def prepare(i):
            if i < len(segs) and i not in jobs and fx["slowmo"] and fx["slow_amount"] >= 15 and rife_tool() and infos[segs[i]["path"]]["fps"] < 100:
                jobs[i] = pool.submit(_rife_windows, segs[i], infos[segs[i]["path"]]["fps"], tmp,
                                      prefer_hw_decode(infos[segs[i]["path"]]))

        fxs = Effects(plan, w, h, k, fx)
        t0 = plan["music_start"]
        total = int(plan["length"] * FPS)
        done = 0
        began = time.time()

        def open_source(i):
            s, inf = segs[i], infos[segs[i]["path"]]
            args = (s["path"], s["anchors"][0][1], max(a[1] for a in s["anchors"]), min(inf["fps"], 240.0),
                    inf["w"] // 2 * 2, inf["h"] // 2 * 2, prefer_hw_decode(inf))
            if s.get("rev"):
                return RewindSource(*args, keep_from=s["rev"]["s_end"])
            return Source(*args)

        def emit(keep):
            for raw in gpu.pop(keep):
                frames.put(raw)

        for si, seg in enumerate(segs):
            for i in range(si, si + 4):
                prepare(i)
            info = infos[seg["path"]]
            sw, sh = info["w"] // 2 * 2, info["h"] // 2 * 2
            fps = min(info["fps"], 240.0)
            low = fps < 100
            log(f"Shot {si + 1}/{len(segs)}: {Path(seg['path']).name} ({info['fps']:.0f} FPS)")
            windows = jobs.pop(si).result() if si in jobs else []
            a, b = sw / sh, w / h
            cover = (b / a, 1.0) if a > b else (1.0, a / b)   # centre crop, keeps the crosshair
            src = ahead.pop(si, None) or open_source(si)
            if si + 1 < len(segs):
                ahead[si + 1] = open_source(si + 1)
            try:
                while done < total and t0 + done / FPS < seg["end"] - 1e-6:
                    if cancel():
                        raise InterruptedError
                    if broken:
                        break
                    t = t0 + done / FPS
                    st = src_time(seg, t)
                    cur, nxt, mix = src.get(st, blend=low)
                    gen = next((g for g in (r.get(st) for r in windows) if g is not None), None)
                    if gen is not None:
                        gpu._upload(4, (gen.shape[1], gen.shape[0]), 3, gen.tobytes())
                    else:
                        gpu.nv12(0, cur, sw, sh)
                        if nxt is not None:
                            gpu.nv12(1, nxt, sw, sh)
                    left = plan["length"] - done / FPS
                    gpu.draw({**fxs.at(t, si), "useRgb": gen is not None, "blend": float(mix),
                              "cover": cover, "k": float(k), "fade": float(min(1.0, max(0.0, left / 0.8)))})
                    emit(2)
                    done += 1
                    if done % 15 == 0:
                        progress(done / total)
            finally:
                src.close()
        emit(0)
        frames.put(None)
        writer.join()
        enc.stdin.close()
        if enc.wait() or broken:
            raise RuntimeError("Encoder failed: " + (tmp / "enc.log").read_text(errors="ignore")[-600:])
        log(f"Rendered {done} frames at {done / max(time.time() - began, 0.01):.0f} FPS")
        finished = True
        progress(1.0)
    finally:
        if enc and enc.poll() is None:
            enc.kill()
            enc.wait()
        if writer and writer.is_alive():
            frames.put(None)
            writer.join(timeout=10)
        for s in ahead.values():
            s.close()
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
        if gpu:
            gpu.release()
        if errlog:
            errlog.close()     # Windows can't delete a file that is still open
        shutil.rmtree(tmp, ignore_errors=True)
        if not finished:       # a cancelled or failed render must not leave half a video behind
            try:
                Path(out_path).unlink(missing_ok=True)
            except OSError:
                pass
