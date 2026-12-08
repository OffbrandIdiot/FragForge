import json, os, sys, traceback
from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QRect, QSize
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QIcon
from PySide6.QtWidgets import *

from ff import common, detect, music, plan, render, audio

AUDIO_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"}

STYLE = """
QWidget { background:#15161b; color:#e8e8ee; font-size:13px; }
QPushButton { background:#272935; border:1px solid #373a4a; border-radius:6px; padding:7px 14px; }
QPushButton:hover { border-color:#ff7a1a; }
QPushButton:disabled { color:#666; }
QPushButton#go { background:#ff7a1a; color:#14100c; font-weight:bold; font-size:16px; padding:12px; }
QPushButton#go:disabled { background:#6b4222; }
QTreeWidget, QPlainTextEdit, QComboBox, QSpinBox { background:#1d1f27; border:1px solid #333643; border-radius:5px; }
QTreeWidget::item { padding:3px; } QTreeWidget::item:selected { background:#3a2a1c; }
QHeaderView::section { background:#232530; border:0; padding:5px; }
QProgressBar { border:1px solid #333643; border-radius:5px; text-align:center; }
QProgressBar::chunk { background:#ff7a1a; }
"""

def pixmap(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy())

class Worker(QThread):
    progress = Signal(float)
    log = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn, self.stop = fn, False

    def run(self):
        try:
            self.done.emit(self.fn(self))
        except InterruptedError:
            self.failed.emit("Cancelled")
        except Exception as e:
            (common.DATA / "error.log").write_text(traceback.format_exc())
            self.failed.emit(str(e) or type(e).__name__)

class Picker(QLabel):
    """Drag = killfeed area, or click = pick outline colour."""
    changed = Signal()

    def __init__(self, cfg):
        super().__init__()
        self.cfg, self.frame, self.pipette, self.anchor = cfg, None, False, None
        self.setFixedSize(960, 540)
        self.setCursor(Qt.CrossCursor)

    def show_frame(self, bgr):
        self.frame = bgr
        self.redraw()

    def redraw(self):
        if self.frame is None:
            return
        h, w = self.frame.shape[:2]
        scale = min(960 / w, 540 / h)
        self.vw, self.vh = int(w * scale), int(h * scale)
        img = self.frame.copy()
        x, y, rw, rh = self.cfg["roi"]
        # preview what the detector sees at its working 1080p scale
        big = cv2.resize(img, (int(w * 1080 / h), 1080))
        bw = big.shape[1]
        cx, cy = int(bw * x), int(1080 * y)
        crop = big[cy:cy + int(1080 * rh), cx:cx + int(bw * rw)]
        self.found = detect.find_boxes(crop, self.cfg["color"], self.cfg["tolerance"]) if crop.size else []
        for bx, by, w2, h2 in self.found:
            f = h / 1080
            cv2.rectangle(img, (int((cx + bx) * f), int((cy + by) * f)),
                          (int((cx + bx + w2) * f), int((cy + by + h2) * f)), (0, 255, 0), max(2, h // 360))
        pm = pixmap(img).scaled(self.vw, self.vh, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        p = QPainter(pm)
        p.setPen(QPen(QColor("#ff7a1a"), 2, Qt.DashLine))
        p.drawRect(QRect(int(x * self.vw), int(y * self.vh), int(rw * self.vw), int(rh * self.vh)))
        p.end()
        canvas = QPixmap(960, 540)
        canvas.fill(QColor("black"))
        p = QPainter(canvas)
        p.drawPixmap(0, 0, pm)
        p.end()
        self.setPixmap(canvas)
        self.changed.emit()

    def _pos(self, e):
        return (min(max(e.position().x() / self.vw, 0), 1), min(max(e.position().y() / self.vh, 0), 1))

    def mousePressEvent(self, e):
        if self.frame is None:
            return
        fx, fy = self._pos(e)
        if self.pipette:
            h, w = self.frame.shape[:2]
            px, py = int(fx * (w - 1)), int(fy * (h - 1))
            # take the reddest pixel nearby so a 1px outline is easy to hit
            patch = self.frame[max(0, py - 3):py + 4, max(0, px - 3):px + 4].reshape(-1, 3).astype(int)
            b, g, r = patch[(patch[:, 2] - patch[:, :2].max(axis=1)).argmax()]
            self.cfg["color"] = [int(r), int(g), int(b)]
            self.pipette = False
            self.redraw()
        else:
            self.anchor = (fx, fy)

    def mouseMoveEvent(self, e):
        if self.anchor:
            (ax, ay), (bx, by) = self.anchor, self._pos(e)
            if abs(bx - ax) > 0.02 and abs(by - ay) > 0.02:
                self.cfg["roi"] = [min(ax, bx), min(ay, by), abs(bx - ax), abs(by - ay)]
                self.redraw()

    def mouseReleaseEvent(self, e):
        self.anchor = None

class Calibrate(QDialog):
    def __init__(self, cfg, path, parent):
        super().__init__(parent)
        self.setWindowTitle("Killfeed setup")
        self.cfg, self.path = dict(cfg), path
        self.info = common.probe(path)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Scrub to a moment where your kill is showing. Drag a box around the killfeed area. "
                             "A green box means it was detected."))
        self.picker = Picker(self.cfg)
        lay.addWidget(self.picker)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, int(self.info["duration"] * 4))
        self.slider.sliderReleased.connect(self.load)
        self.slider.actionTriggered.connect(lambda _: None if self.slider.isSliderDown() else self.load())
        lay.addWidget(self.slider)
        self.clock = QLabel()
        lay.addWidget(self.clock)
        row = QHBoxLayout()
        pip = QPushButton("Pipette: click the red outline")
        pip.clicked.connect(lambda: setattr(self.picker, "pipette", True))
        self.swatch = QLabel()
        self.swatch.setFixedSize(30, 22)
        self.tol = QSlider(Qt.Horizontal)
        self.tol.setRange(10, 90)
        self.tol.setValue(self.cfg["tolerance"])
        self.tol.valueChanged.connect(lambda v: (self.cfg.update(tolerance=v), self.picker.redraw()))
        reset = QPushButton("Reset")
        reset.clicked.connect(self.reset)
        row.addWidget(pip)
        row.addWidget(self.swatch)
        row.addWidget(QLabel("Tolerance"))
        row.addWidget(self.tol)
        row.addWidget(reset)
        lay.addLayout(row)
        self.status = QLabel()
        lay.addWidget(self.status)
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.picker.changed.connect(self.update_status)
        self.load()

    def update_status(self):
        r, g, b = self.cfg["color"]
        self.swatch.setStyleSheet(f"background: rgb({r},{g},{b});")
        self.status.setText(f"Detected in this frame: {len(self.picker.found)}")

    def reset(self):
        for k in ("roi", "color", "tolerance"):
            self.cfg[k] = common.DEFAULTS[k]
        self.tol.setValue(self.cfg["tolerance"])
        self.picker.redraw()

    def load(self):
        t = self.slider.value() / 4
        self.clock.setText(f"{int(t // 60)}:{t % 60:05.2f}")
        r = common.run([common.tool("ffmpeg"), "-v", "error", "-hwaccel", "auto", "-ss", str(t), "-i", self.path,
                        "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"])
        img = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR) if r.stdout else None
        if img is not None:
            self.picker.show_frame(img)

class ClipTree(QTreeWidget):
    """Reorders its own rows; files dropped on it are passed up to the window."""
    def dragEnterEvent(self, e):
        e.ignore() if e.mimeData().hasUrls() else super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        e.ignore() if e.mimeData().hasUrls() else super().dragMoveEvent(e)

    def dropEvent(self, e):
        e.ignore() if e.mimeData().hasUrls() else super().dropEvent(e)

class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.cfg = common.load_cfg()
        self.song, self.worker = None, None
        self.output_dir = Path(self.cfg.get("output_dir")) if self.cfg.get("output_dir") else None
        self.extend_state = None
        self.extend_target = None
        self.scanned = {}      # clip path -> list of moments
        self.setWindowTitle("FragForge")
        self.setAcceptDrops(True)
        self.resize(1100, 720)
        root = QWidget()
        self.setCentralWidget(root)
        lay = QHBoxLayout(root)

        left = QVBoxLayout()
        lay.addLayout(left, 3)
        top = QHBoxLayout()
        for text, fn in (("Choose song", self.pick_song), ("Add clips", self.pick_clips),
                         ("Output folder", self.pick_output_folder), ("Extend edit", self.pick_extend),
                         ("Remove", self.remove), ("Killfeed setup", self.calibrate)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            top.addWidget(b)
        left.addLayout(top)
        self.song_label = QLabel("No song yet. You can drag files straight into this window.")
        left.addWidget(self.song_label)
        self.tree = ClipTree()
        self.tree.setHeaderLabels(["Clips and kills (drag to reorder)", "Info", "★"])
        self.tree.setColumnWidth(0, 380)
        self.tree.setColumnWidth(1, 220)
        self.tree.setDragDropMode(QAbstractItemView.InternalMove)
        self.tree.setIconSize(QSize(190, 26))
        self.tree.itemClicked.connect(self.toggle_star)
        left.addWidget(self.tree, 1)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setFixedHeight(110)
        left.addWidget(self.log)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        left.addWidget(self.bar)

        side = QVBoxLayout()
        lay.addLayout(side, 1)
        form = QFormLayout()
        self.ratio = QComboBox()
        self.ratio.addItems(render.SIZES)
        self.ratio.setCurrentText(self.cfg["ratio"])
        self.order = QComboBox()
        self.order.addItems(["Auto", "Chronological", "Manual"])
        self.order.setCurrentText(self.cfg["order"])
        self.intensity = QSlider(Qt.Horizontal)
        self.intensity.setRange(0, 100)
        self.intensity.setValue(self.cfg["intensity"])
        self.game = QCheckBox("Keep game sound")
        self.game.setChecked(self.cfg["game_audio"])
        self.voice = QCheckBox("Remove voices")
        self.voice.setChecked(self.cfg["remove_voice"])
        if not audio.voice_tool():
            self.voice.setEnabled(False)
            self.voice.setToolTip("bin/deep-filter is missing - run build.bat again")
        self.game.toggled.connect(lambda on: self.voice.setEnabled(on and bool(audio.voice_tool())))
        self.track = QSpinBox()
        self.track.setRange(1, 8)
        self.track.setValue(self.cfg["audio_track"])
        self.track.setToolTip("If your recordings have game and mic on separate tracks, pick the game one")
        self.extension_metadata = QCheckBox("Save extension metadata")
        self.extension_metadata.setChecked(self.cfg.get("extension_metadata", True))
        self.extension_metadata.setToolTip("Stores a small sidecar file so this edit can be extended later.")
        form.addRow("Ratio", self.ratio)
        form.addRow("Order", self.order)
        form.addRow("Effects", self.intensity)
        form.addRow(self.game)
        form.addRow(self.voice)
        form.addRow("Audio track", self.track)
        form.addRow(self.extension_metadata)
        side.addLayout(form)
        side.addStretch(1)
        self.scan_btn = QPushButton("Find kills")
        self.scan_btn.clicked.connect(lambda: self.start_scan(False))
        self.go = QPushButton("MAKE EDIT")
        self.go.setObjectName("go")
        self.go.clicked.connect(self.make)
        self.cancel = QPushButton("Cancel")
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(lambda: self.worker and setattr(self.worker, "stop", True))
        for b in (self.scan_btn, self.go, self.cancel):
            side.addWidget(b)
        if not common.tool("ffmpeg"):
            self.say("FFmpeg is missing from the bin folder. Run build.bat again.")

    # ---- files
    def say(self, s):
        self.log.appendPlainText(s)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_files([u.toLocalFile() for u in e.mimeData().urls()])

    def add_files(self, files):
        for f in files:
            path = Path(f)
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if ext in AUDIO_EXT:
                self.song = f
                self.song_label.setText("Song: " + path.name)
                continue
            if f in self.clips():
                continue
            # Detect video by its actual streams, not its filename extension.
            # This lets FFmpeg-supported containers/codecs work without keeping
            # an ever-growing list of extensions in the UI.
            try:
                common.probe(f)
            except Exception as e:
                self.say(f"Skipped {path.name}: not a readable video ({e})")
                continue
            it = QTreeWidgetItem([path.name, "not scanned"])
            it.setData(0, Qt.UserRole, f)
            it.setFlags((it.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsDropEnabled)
            it.setCheckState(0, Qt.Checked)
            self.tree.addTopLevelItem(it)

    def pick_song(self):
        f, _ = QFileDialog.getOpenFileName(self, "Song", "", "Audio (*.mp3 *.wav *.flac *.m4a *.ogg *.aac)")
        if f:
            self.add_files([f])

    def pick_clips(self):
        f, _ = QFileDialog.getOpenFileNames(self, "Clips", "", "Video files (all formats) (*)")
        self.add_files(f)

    def pick_output_folder(self):
        start = str(self.output_dir or (Path(self.song).parent if self.song else Path.home()))
        folder = QFileDialog.getExistingDirectory(self, "Choose output folder", start)
        if folder:
            self.output_dir = Path(folder)
            self.cfg["output_dir"] = folder
            common.save_cfg(self.cfg)
            self.say(f"Output folder: {folder}")

    def pick_extend(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a FragForge edit to extend", "",
                                               "MP4 video (*.mp4)")
        if not path:
            return
        sidecar = Path(path + ".fragforge.json")
        try:
            state = json.loads(sidecar.read_text(encoding="utf-8"))
            if not state.get("song") or not Path(state["song"]).is_file():
                raise ValueError("The original music file is missing.")
            if not Path(path).is_file() or not state.get("last_end"):
                raise ValueError("The edit or its saved extension point is missing.")
        except Exception as e:
            return self.say(f"Can't extend this file: {e}. It needs FragForge extension data from a previous render.")
        self.extend_target = Path(path)
        self.extend_state = state
        self.song = state["song"]
        self.song_label.setText("Song: " + Path(self.song).name + "  ·  extending " + Path(path).name)
        saved = state.get("cfg", {})
        self.ratio.setCurrentText(saved.get("ratio", self.ratio.currentText()))
        self.order.setCurrentText(saved.get("order", self.order.currentText()))
        self.intensity.setValue(int(saved.get("intensity", self.intensity.value())))
        self.game.setChecked(bool(saved.get("game_audio", self.game.isChecked())))
        self.voice.setChecked(bool(saved.get("remove_voice", self.voice.isChecked())))
        self.track.setValue(int(saved.get("audio_track", self.track.value())))
        self.say("Edit loaded. Add more clips, scan them, then click MAKE EDIT. Only the new section will be rendered.")

    def items(self):
        return [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]

    def clips(self):
        return [i.data(0, Qt.UserRole) for i in self.items()]

    def remove(self):
        for it in self.tree.selectedItems():
            if it.parent() is None:
                self.scanned.pop(it.data(0, Qt.UserRole), None)
                self.tree.takeTopLevelItem(self.tree.indexOfTopLevelItem(it))

    def toggle_star(self, it, col):
        m = it.data(0, Qt.UserRole + 1)
        if col == 2 and m is not None:
            star = it.text(2) != "★"
            it.setText(2, "★" if star else "☆")

    def settings(self):
        self.cfg.update(ratio=self.ratio.currentText(), order=self.order.currentText(),
                        intensity=self.intensity.value(), game_audio=self.game.isChecked(),
                        remove_voice=self.voice.isChecked() and self.voice.isEnabled(),
                        audio_track=self.track.value(),
                        extension_metadata=self.extension_metadata.isChecked())
        common.save_cfg(self.cfg)
        return dict(self.cfg)

    def calibrate(self):
        sel = self.tree.currentItem()
        while sel is not None and sel.parent() is not None:
            sel = sel.parent()
        path = sel.data(0, Qt.UserRole) if sel else (self.clips() or [None])[0]
        if not path:
            return self.say("Add a clip first.")
        try:
            d = Calibrate(self.cfg, path, self)
        except Exception as e:
            return self.say(str(e))
        if d.exec():
            self.cfg.update({k: d.cfg[k] for k in ("roi", "color", "tolerance")})
            common.save_cfg(self.cfg)
            for it in self.items():
                it.takeChildren()
                it.setText(1, "not scanned")
            self.scanned.clear()

    # ---- work
    def busy(self, on):
        for w in (self.go, self.scan_btn, self.tree):
            w.setEnabled(not on)
        self.cancel.setEnabled(on)

    def launch(self, fn, done):
        self.busy(True)
        self.bar.setValue(0)
        w = self.worker = Worker(fn)
        w.progress.connect(lambda f: self.bar.setValue(int(f * 1000)))
        w.log.connect(self.say)
        w.failed.connect(lambda s: (self.busy(False), self.say("Stopped: " + s)))
        w.done.connect(lambda r: (self.busy(False), done(r)))
        w.start()

    def start_scan(self, then_render):
        cfg = self.settings()
        todo = [p for p in self.clips() if p not in self.scanned or self.scanned[p] != cfg["audio_track"]]
        if not todo:
            return self.render_now() if then_render else self.say("Everything is already scanned.")

        def job(w):
            out = {}
            for i, p in enumerate(todo):
                w.log.emit(f"Scanning {Path(p).name}...")
                try:
                    info = common.probe(p)
                    kills = detect.scan(p, cfg, lambda f: w.progress.emit((i + f) / len(todo)), lambda: w.stop)
                    out[p] = (info, detect.moments(p, kills))
                    w.log.emit(f"  {len(kills)} kills")
                except InterruptedError:
                    raise
                except Exception as e:
                    w.log.emit(f"  skipped: {e}")
            return out

        def done(res):
            for it in self.items():
                p = it.data(0, Qt.UserRole)
                if p not in res:
                    continue
                info, moms = res[p]
                it.takeChildren()
                self.scanned[p] = cfg["audio_track"]
                n = sum(len(m["kills"]) for m in moms)
                it.setText(1, f"{info['fps']:.0f} FPS · {info['duration'] / 60:.1f} min · {n} kills")
                for m in moms:
                    t = m["kills"][0]["t"]
                    c = QTreeWidgetItem([f"{int(t // 60)}:{t % 60:04.1f}",
                                         f"{len(m['kills'])}K" if len(m["kills"]) > 1 else "1 kill", "☆"])
                    c.setData(0, Qt.UserRole + 1, m)
                    c.setIcon(0, QIcon(m["kills"][0]["png"]))
                    c.setFlags((c.flags() | Qt.ItemIsUserCheckable) & ~(Qt.ItemIsDropEnabled | Qt.ItemIsDragEnabled))
                    c.setCheckState(0, Qt.Checked)
                    it.addChild(c)
                it.setExpanded(True)
            if then_render:
                self.render_now()
            else:
                self.say("Scan done. Untick anything you don't want, star your favourites.")

        self.launch(job, done)

    def make(self):
        if not self.song:
            return self.say("Choose a song first.")
        if not self.clips():
            return self.say("Add some clips first.")
        self.start_scan(True)

    def selected_moments(self):
        out = []
        for top in self.items():
            if top.checkState(0) != Qt.Checked:
                continue
            for i in range(top.childCount()):
                c = top.child(i)
                m = dict(c.data(0, Qt.UserRole + 1))
                m["on"] = c.checkState(0) == Qt.Checked
                m["star"] = c.text(2) == "★"
                out.append(m)
        return [m for m in out if m["on"]]

    def render_now(self):
        cfg = self.settings()
        moms = self.selected_moments()
        if not moms:
            return self.say("No kills found. Open Killfeed setup and check you get a green box.")
        extending = bool(self.extend_state and self.extend_target)
        if extending:
            out = str(self.extend_target)
            state = dict(self.extend_state)
        else:
            folder = self.output_dir or (Path(self.song).parent if self.song else Path.home())
            folder.mkdir(parents=True, exist_ok=True)
            out, _ = QFileDialog.getSaveFileName(self, "Save edit", str(folder / "edit.mp4"), "MP4 (*.mp4)")
            if not out:
                return
            state = None
        inputs = {os.path.normcase(os.path.abspath(p)) for p in [self.song, *self.clips()]}
        if not extending and os.path.normcase(os.path.abspath(out)) in inputs:
            return self.say("Pick a new file name - that one is one of your inputs.")
        song = self.song

        def job(w):
            w.log.emit("Listening to the song...")
            mus = music.analyze(song)
            w.log.emit(f"{mus['bpm']:.0f} BPM, {len(mus['drops'])} drops found")
            start_time = float(state["last_end"]) if extending else 0.0
            p = plan.build(moms, mus, cfg["order"], start_time=start_time)
            if p["skipped"]:
                w.log.emit(f"Song ran out: {p['skipped']} moments left out")
            if extending:
                chunk = str(Path(out).with_name(Path(out).stem + ".fragforge_append.mp4"))
                w.log.emit("Rendering only the new section...")
                render.render(p, song, chunk, cfg, w.progress.emit, w.log.emit, lambda: w.stop)
                w.log.emit("Appending new section to the existing edit...")
                concat_list = Path(out + ".concat.txt")
                combined = Path(out + ".combined.mp4")
                try:
                    def ffquote(value):
                        return str(Path(value).resolve()).replace("\\", "/").replace("'", "'\\''")
                    concat_list.write_text("ffconcat version 1.0\n" +
                                           f"file '{ffquote(out)}'\nfile '{ffquote(chunk)}'\n",
                                           encoding="utf-8")
                    r = common.run([common.tool("ffmpeg"), "-y", "-v", "error", "-f", "concat",
                                    "-safe", "0", "-i", str(concat_list), "-c", "copy",
                                    "-movflags", "+faststart", str(combined)])
                    if r.returncode:
                        raise RuntimeError(r.stderr.decode(errors="ignore")[-700:])
                    os.replace(combined, out)
                finally:
                    concat_list.unlink(missing_ok=True)
                    Path(chunk).unlink(missing_ok=True)
                    combined.unlink(missing_ok=True)
            else:
                render.render(p, song, out, cfg, w.progress.emit, w.log.emit, lambda: w.stop)
            return {"out": out, "last_end": p["segments"][-1]["end"], "song": song, "cfg": cfg}

        def done(result):
            metadata = {"song": result["song"], "last_end": result["last_end"], "cfg": result["cfg"]}
            sidecar = Path(result["out"] + ".fragforge.json")
            if result["cfg"].get("extension_metadata", True):
                sidecar.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            else:
                sidecar.unlink(missing_ok=True)
            self.extend_state = None
            self.extend_target = None
            self.say(f"Done: {result['out']}")

        self.launch(job, done)

    def closeEvent(self, e):
        if self.worker and self.worker.isRunning():
            self.worker.stop = True
            self.worker.wait(15000)
        e.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    icon = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / "icon.ico"
    app.setWindowIcon(QIcon(str(icon)))
    win = Main()
    win.show()
    sys.exit(app.exec())
