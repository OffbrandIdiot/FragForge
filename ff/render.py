"""GPU renderer: automatic FFmpeg hardware decode/encode with software fallbacks."""
import queue, shutil, subprocess, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import moderngl
import numpy as np
from .common import tool, popen, run, probe, read_exact
from . import audio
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
uniform vec2 res, cover, offset;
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
    d = mat2(c, s, -s, c) * d / zoom;
    vec2 q = d / res + 0.5 + offset / res;
    if (glitch > 0.01) {
        float row = floor(p.y * 24.0);
        float n = fract(sin(row * 91.7 + floor(time * 30.0) * 13.1) * 43758.5);
        if (n > 0.65) q.x += (n - 0.82) * 0.25 * glitch;
    }
    vec3 col = shot(q);
    if (radial > 0.004) {
        for (int i = 1; i < 10; i++) col += fetch(0.5 + (q - 0.5) * (1.0 - radial * float(i) / 9.0));
        col /= 10.0;
    }
    if (abs(whip) > 0.02) {
        for (int i = 1; i < 12; i++) col += fetch(q + vec2(whip * 0.16 * (float(i) / 11.0 - 0.5), 0.0));
        col /= 12.0;
    }
    col = clamp(col, 0.0, 1.0);
    col = mix(col, col * col * (3.0 - 2.0 * col), 0.28 * k);
    float g = dot(col, vec3(0.2126, 0.7152, 0.0722));
    col = mix(vec3(g), col, 1.0 + 0.25 * k - mono);
    float r = length((p - 0.5) * 2.0) / 1.414;
    col *= 1.0 - 0.45 * k * pow(clamp(r - 0.35, 0.0, 1.0), 1.5);
    col = mix(col, vec3(1.0), flash) * fade;
    color = vec4(clamp(col, 0.0, 1.0).bgr, 1.0);   // BGRA out for the encoder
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
        self.fbo = self.ctx.simple_framebuffer((w, h), components=4)
        self.fbo.use()
        for i, n in enumerate(("y0", "c0", "y1", "c1", "rgb")):
            self.prog[n].value = i
        self.prog["res"].value = (w, h)
        self.tex = {}
        # read back through a ring of buffers so the GPU never sits waiting
        self.ring = [self.ctx.buffer(reserve=w * h * 4) for _ in range(3)]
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

    def draw(self, uniforms):
        for name, v in uniforms.items():
            if name in self.prog:
                self.prog[name].value = v
        self.vao.render(moderngl.TRIANGLE_STRIP)
        buf = self.ring[self.n % 3]
        self.n += 1
        self.fbo.read_into(buf, components=4, alignment=1)
        self.pending.append(buf)

    def pop(self, keep=2):
        while len(self.pending) > keep:
            yield self.pending.pop(0).read()

    def release(self):
        self.ctx.release()

class Source:
    """Decodes one shot on a background thread (NVDEC when available)."""
    def __init__(self, path, start, end, fps, w, h):
        self.start, self.fps, self.path = start, fps, path
        self.size = w * h * 3 // 2
        self.count = int((end - start) * fps) + 4
        self.q = queue.Queue(maxsize=12)
        self.dead = False
        self.p = None
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()
        self.i, self.cur = 0, self.q.get()
        if self.cur is None:
            raise ValueError(f"Could not decode {Path(path).name}")
        self.nxt = self.q.get()

    def _pump(self):
        # FFmpeg chooses the best hardware decoder available for this codec/GPU.
        # If that path cannot decode the clip, retry with the original software path.
        for hw in (["-hwaccel", "auto"], []):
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
        pos = max(0.0, (t - self.start) * self.fps)
        while int(pos) > self.i and self.nxt is not None:
            self.cur, self.nxt = self.nxt, self.q.get()
            self.i += 1
        frac = min(max(pos - self.i, 0.0), 1.0)
        if self.nxt is None:
            return self.cur, None, 0.0
        if blend and 0.08 < frac < 0.92:
            return self.cur, self.nxt, frac
        return (self.nxt if frac >= 0.5 else self.cur), None, 0.0

    def close(self):
        self.dead = True
        if self.p:
            self.p.kill()
        self.thread.join(timeout=5)

def rife_tool():
    return tool("rife-ncnn-vulkan")

class Rife:
    """AI in-between frames (4x) for the slow-motion part of a low-FPS shot."""
    def __init__(self, path, t0, t1, fps, tmp):
        self.t0, self.t1, self.fps, self.files = t0, t1, fps, []
        d = Path(tempfile.mkdtemp(dir=tmp))
        (d / "in").mkdir()
        (d / "out").mkdir()
        run([tool("ffmpeg"), "-v", "error", "-hwaccel", "auto", "-ss", f"{t0:.4f}", "-i", str(path),
             "-t", f"{t1 - t0:.4f}", "-an", "-vf", f"fps={fps:.5f}", "-compression_level", "1",
             str(d / "in" / "%08d.png")])
        n = len(list((d / "in").iterdir()))
        if n < 2:
            return
        exe = rife_tool()
        run([exe, "-i", str(d / "in"), "-o", str(d / "out"), "-n", str(n * 4), "-j", "4:4:4",
             "-m", str(Path(exe).parent / "rife-v4.6"), "-f", "%08d.png"])
        self.files = sorted((d / "out").iterdir())

    def get(self, t):
        if not self.files or not self.t0 <= t < self.t1:
            return None
        i = min(len(self.files) - 1, int(round((t - self.t0) * self.fps * 4)))
        return cv2.imdecode(np.fromfile(self.files[i], np.uint8), cv2.IMREAD_COLOR)

def encoder():
    """Pick the first hardware H.264 encoder that actually works, else use x264."""
    candidates = [
        ("NVIDIA NVENC", ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19", "-b:v", "0"]),
        ("AMD AMF", ["-c:v", "h264_amf", "-quality", "balanced", "-rc", "cqp", "-qp_i", "19", "-qp_p", "19"]),
        ("Intel Quick Sync", ["-c:v", "h264_qsv", "-preset", "faster", "-global_quality", "19"]),
    ]
    for name, args in candidates:
        r = run([tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=s=640x360:d=0.1,format=bgra",
                 *args, "-frames:v", "1", "-f", "null", "-"])
        if r.returncode == 0:
            return name, args
    return "CPU (x264)", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]

class Effects:
    """Per-frame shader settings. Kills rotate through four looks."""
    def __init__(self, plan, w, h, k):
        self.plan, self.w, self.h, self.k = plan, w, h, k
        self.beats = np.array(plan["beats"])
        self.all = np.array(plan["all_beats"])
        n = 0
        self.style = []
        for s in plan["segments"]:
            self.style.append(n)
            n += len(s["kills"])

    def at(self, t, si):
        k, seg = self.k, self.plan["segments"][si]
        u = dict(zoom=1.0, angle=0.0, radial=0.0, whip=0.0, split=0.0, glitch=0.0, mono=0.0, flash=0.0)
        shake = 0.0
        for i, kill in enumerate(seg["kills"]):
            d = t - kill["out"]
            style = (self.style[si] + i) % 4
            big = 1.6 if kill["drop"] else 1.0
            if -0.14 < d < 0:   # creep in before the shot
                u["zoom"] += 0.05 * k * (1 + d / 0.14)
            elif d >= 0:
                hit = float(np.exp(-d * 10)) * k * big
                u["zoom"] += 0.16 * hit + 0.07 * k * min(d, 0.6)   # punch, then slow push-in
                u["radial"] += 0.12 * float(np.exp(-d * 16)) * k * big
                u["split"] += 14 * hit
                shake += 24 * hit
                u["flash"] += (0.8 if kill["drop"] else 0.18) * k * float(np.exp(-d * 18))
                if style == 1:
                    u["angle"] += 0.07 * float(np.exp(-d * 6)) * k * (1 if self.style[si] % 8 < 4 else -1)
                    u["zoom"] += 0.08 * float(np.exp(-d * 6)) * k
                elif style == 2:
                    u["glitch"] += k * max(0.0, 1 - d / 0.18)
                    u["split"] += 18 * hit
                elif style == 3:
                    u["mono"] = max(u["mono"], 0.9 * k * max(0.0, 1 - d / 0.5))
                    u["flash"] += 0.35 * hit
        j = int(np.searchsorted(self.beats, t, "right")) - 1
        if j >= 0:   # bounce on the beat in loud parts
            gi = max(0, min(len(self.plan["energy"]) - 1,
                            int(np.searchsorted(self.all, self.beats[j], "right")) - 1))
            e = self.plan["energy"][gi]
            u["zoom"] += float(0.025 * k * e * e * np.exp(-(t - self.beats[j]) * 12))
        # transition across every cut: whip left, whip right, zoom through
        w, edge = 0.0, 0.0
        if t - seg["start"] < 0.11 and si:
            w, edge = 1 - (t - seg["start"]) / 0.11, -1
            kind = (si - 1) % 3
        elif seg["end"] - t < 0.11 and si < len(self.plan["segments"]) - 1:
            w, edge = 1 - (seg["end"] - t) / 0.11, 1
            kind = si % 3
        dx = shake * float(np.sin(t * 97))
        dy = shake * float(np.cos(t * 131))
        if edge:
            if kind == 2:
                u["radial"] += 0.35 * w * k
                u["zoom"] += 0.35 * w * w * k
            else:
                direction = 1 if kind == 0 else -1
                u["whip"] = w * k * direction * 2
                dx += edge * direction * w * w * self.w * 0.3 * k
                u["zoom"] += 0.1 * w * k
        u["zoom"] += shake / min(self.w, self.h) * 2.2
        u["flash"] = min(u["flash"], 0.85)
        u["offset"] = (dx, dy)
        u["time"] = float(t)
        return {n: v if n == "offset" else float(v) for n, v in u.items()}

def _overlay_feed(img, feed, seg, t):
    """Vertical/square crops lose the corner killfeed, so redraw your entry up top."""
    y = int(img.shape[0] * 0.1)
    for k in [k for k in seg["kills"] if 0 <= t - k["out"] < 2.2][-3:]:
        if k["png"] not in feed:
            c = cv2.imdecode(np.fromfile(k["png"], np.uint8), cv2.IMREAD_COLOR)
            s = min(1.5, img.shape[1] * 0.8 / c.shape[1])
            feed[k["png"]] = cv2.cvtColor(cv2.resize(c, None, fx=s, fy=s), cv2.COLOR_BGR2BGRA)
        c = feed[k["png"]]
        x = (img.shape[1] - c.shape[1]) // 2
        img[y:y + c.shape[0], x:x + c.shape[1]] = c
        y += c.shape[0] + 8

def _rife_windows(seg, fps, tmp):
    spans = []
    for kl in seg["kills"]:
        a, b = max(0.0, kl["src"] - 0.15), max(kl["src"] + 0.15, seg["anchors"][-1][1] + 0.03)
        b = min(b, kl["src"] + 0.45)
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(b, spans[-1][1])
        else:
            spans.append([a, b])
    return [Rife(seg["path"], a, b, fps, tmp) for a, b in spans]

def render(plan, music_path, out_path, cfg, progress=lambda f: None, log=lambda s: None,
           cancel=lambda: False, scale=1.0):
    w, h = (int(v * scale) // 2 * 2 for v in SIZES[cfg["ratio"]])
    k = cfg["intensity"] / 100.0
    segs = plan["segments"]
    infos = {s["path"]: probe(s["path"]) for s in segs}
    tmp = Path(tempfile.mkdtemp(prefix="fragforge_"))
    enc = gpu = writer = pool = None
    frames = queue.Queue(maxsize=16)
    try:
        log("Mixing audio...")
        wav = tmp / "mix.wav"
        audio.mix(plan, music_path, cfg, wav, log)
        gpu = GPU(w, h)
        enc_name, enc_args = encoder()
        log(f"Effects on: {gpu.name} | decoder: FFmpeg auto (GPU when supported) | encoder: {enc_name}")
        errlog = open(tmp / "enc.log", "wb")
        enc = popen([tool("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
                     "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-i", str(wav), *enc_args,
                     "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart",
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
            if i < len(segs) and i not in jobs and rife_tool() and infos[segs[i]["path"]]["fps"] < 100:
                jobs[i] = pool.submit(_rife_windows, segs[i], infos[segs[i]["path"]]["fps"], tmp)

        fx = Effects(plan, w, h, k)
        t0 = plan["music_start"]
        total = int(plan["length"] * FPS)
        done, feed, overlays = 0, {}, []
        vertical = cfg["ratio"] in ("9:16", "1:1")
        began = time.time()

        def emit(keep):
            for raw in gpu.pop(keep):
                seg, t = overlays.pop(0)
                if vertical:
                    img = np.frombuffer(raw, np.uint8).reshape(h, w, 4).copy()
                    _overlay_feed(img, feed, seg, t)
                    raw = img.tobytes()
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
            src = Source(seg["path"], seg["anchors"][0][1], seg["anchors"][-1][1], fps, sw, sh)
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
                    gpu.draw({**fx.at(t, si), "useRgb": gen is not None, "blend": float(mix),
                              "cover": cover, "k": float(k), "fade": float(min(1.0, max(0.0, left / 0.8)))})
                    overlays.append((seg, t))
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
        progress(1.0)
    finally:
        if enc and enc.poll() is None:
            enc.kill()
            enc.wait()
        if writer and writer.is_alive():
            frames.put(None)
            writer.join(timeout=10)
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
        if gpu:
            gpu.release()
        shutil.rmtree(tmp, ignore_errors=True)
