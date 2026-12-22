import os, shutil, sys, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PySide6.QtCore import Qt, QThread, Signal, QSize
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import *

from ff import common, demo, detect, gpus, killtype, music, plan, render, audio, styles
from ff.advanced import Advanced

AUDIO_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"}
SONG_FILTER = "Audio or MP4 (*.mp3 *.wav *.flac *.m4a *.ogg *.aac *.mp4)"
VIDEO_FILTER = "Video files (all formats) (*)"
RATIO_TIP = ("16:9 = normal widescreen (1920x1080)\n"
             "9:16 = vertical 1080x1920 for YouTube Shorts, Reels and TikTok - the centre of the picture is "
             "kept, so your crosshair stays in frame")

# Theme taken from the logo: near-black panels, white text, one orange (#FF7A1A) for everything that matters.
ORANGE = "stop:0 #FFA24A, stop:0.5 #FF7A1A, stop:1 #F25C05"
STYLE = """
QWidget { color:#f5f5fa; font-size:13px; background:transparent; }
QMainWindow, QDialog, QMainWindow > QWidget {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #0b0b0e, stop:0.5 #111114, stop:1 #15161b);
}
QLabel { background:transparent; }
QLabel:disabled { color:#7c7c88; }
QToolTip { background:#15161b; color:#f5f5fa; border:1px solid #FF7A1A; border-radius:6px; padding:5px; }

QTabWidget::pane { border:1px solid #2a2c34; border-radius:12px; background:rgba(21, 22, 27, 190); top:-1px; }
QTabBar::tab {
    background:#15161b; border:1px solid #2a2c34; border-bottom:none;
    border-top-left-radius:9px; border-top-right-radius:9px;
    padding:9px 26px; margin-right:3px; color:#a8a8b3;
}
QTabBar::tab:hover { color:#ffffff; }
QTabBar::tab:selected {
    color:#ffffff; background:#1d1e25;
    border-bottom:3px solid qlineargradient(x1:0, y1:0, x2:1, y2:0, ORANGE_STOPS);
}

QPushButton {
    background:#1d1e25; border:1px solid #33353f; border-radius:8px; padding:8px 15px; color:#f5f5fa;
}
QPushButton:hover { border:1px solid #FF7A1A; background:#25262e; }
QPushButton:pressed { background:#3a2412; }
QPushButton:disabled { color:#62626d; border-color:#26272e; background:#141519; }
QPushButton#go {
    background:qlineargradient(x1:0, y1:0, x2:1, y2:0, ORANGE_STOPS);
    color:#15161b; font-weight:bold; font-size:17px; padding:13px; border:none; border-radius:10px;
}
QPushButton#go:hover { background:qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FFB466, stop:0.5 #FF8D3A, stop:1 #FF7020); }
QPushButton#go:pressed { background:#D9560A; }
QPushButton#go:disabled { background:#3a2c20; color:#7a6a5c; }

QTreeWidget, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget {
    background:rgba(14, 14, 17, 230); border:1px solid #2a2c34; border-radius:7px; padding:3px;
    selection-color:#ffffff; selection-background-color:#C4550A;
}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover { border-color:#FF7A1A; }
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus { border-color:#FF7A1A; }
QComboBox QAbstractItemView { background:#15161b; border:1px solid #FF7A1A; outline:0; }
QComboBox::drop-down { border:none; width:24px; }
QComboBox::down-arrow { image:url("UI_DIR/down.png"); width:10px; height:10px; }
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled { color:#62626d; }
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button { border:none; width:20px; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image:url("UI_DIR/up.png"); width:8px; height:8px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image:url("UI_DIR/down.png"); width:8px; height:8px; }
QPlainTextEdit { color:#d4d4dc; }
QTreeWidget::item, QListWidget::item { padding:4px; border-radius:5px; }
QTreeWidget::item:hover, QListWidget::item:hover { background:rgba(255, 122, 26, 40); }
QTreeWidget::item:selected, QListWidget::item:selected { background:rgba(255, 122, 26, 130); }
QHeaderView::section {
    background:#1d1e25; color:#f5f5fa; border:0; border-bottom:1px solid #FF7A1A; padding:6px;
}

QProgressBar {
    background:rgba(14, 14, 17, 230); border:1px solid #2a2c34; border-radius:7px; text-align:center;
    color:#ffffff; min-height:18px;
}
QProgressBar::chunk { border-radius:6px; background:qlineargradient(x1:0, y1:0, x2:1, y2:0, ORANGE_STOPS); }

QSlider::groove:horizontal { height:6px; border-radius:3px; background:#2a2c34; }
QSlider::sub-page:horizontal { border-radius:3px; background:qlineargradient(x1:0, y1:0, x2:1, y2:0, ORANGE_STOPS); }
QSlider::handle:horizontal {
    width:16px; height:16px; margin:-6px 0; border-radius:8px; background:#f5f5fa; border:2px solid #FF7A1A;
}
QSlider::handle:horizontal:hover { border-color:#FFA24A; }

QCheckBox { spacing:8px; background:transparent; }
QCheckBox::indicator, QTreeWidget::indicator { width:16px; height:16px; border-radius:5px; border:1px solid #4a4d5b; background:#0e0e11; }
QCheckBox::indicator:hover, QTreeWidget::indicator:hover { border-color:#FF7A1A; }
QCheckBox::indicator:checked, QTreeWidget::indicator:checked { border:1px solid #FF7A1A; background:#FF7A1A; image:url("UI_DIR/check.png"); }
QCheckBox::indicator:disabled { border-color:#2a2c34; background:#141519; }
QCheckBox:disabled { color:#62626d; }
QSlider::sub-page:horizontal:disabled { background:#3a3c46; }
QSlider::handle:horizontal:disabled { background:#62626d; border-color:#3a3c46; }

QGroupBox {
    border:1px solid #2a2c34; border-radius:12px; margin-top:20px; padding:12px 8px 8px 8px;
    background:rgba(24, 25, 31, 200); font-weight:bold;
}
QGroupBox::title { subcontrol-origin:margin; left:14px; padding:0 6px; color:#FF7A1A; }
QFrame#card { border:1px solid #2a2c34; border-radius:10px; background:rgba(29, 30, 37, 220); }
QFrame#card:hover { border-color:#FF7A1A; }
QScrollArea { border:none; background:transparent; }
QScrollArea > QWidget > QWidget { background:transparent; }
QScrollBar:vertical { background:transparent; width:10px; margin:2px; }
QScrollBar::handle:vertical { border-radius:4px; min-height:30px; background:#3a3c46; }
QScrollBar::handle:vertical:hover { background:#FF7A1A; }
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page { background:none; height:0; }
QDialogButtonBox QPushButton { min-width:80px; }
""".replace("ORANGE_STOPS", ORANGE).replace("UI_DIR", (common.ROOT / "assets" / "ui").as_posix())

def open_path(p):
    """Open a file or folder with whatever Windows uses for it. -> False if that isn't possible."""
    try:
        os.startfile(str(p))
        return True
    except (AttributeError, OSError):
        return False

def set_quietly(widget, setter, value):
    """Change a widget from code without its signals firing."""
    widget.blockSignals(True)
    getattr(widget, setter)(value)
    widget.blockSignals(False)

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
            (common.DATA / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            self.failed.emit(str(e) or type(e).__name__)

class ClipTree(QTreeWidget):
    """Reorders its own rows; files dropped on it are passed up to the window."""
    def dragEnterEvent(self, e):
        e.ignore() if e.mimeData().hasUrls() else super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        e.ignore() if e.mimeData().hasUrls() else super().dragMoveEvent(e)

    def dropEvent(self, e):
        e.ignore() if e.mimeData().hasUrls() else super().dropEvent(e)

class DemoTab(QWidget):
    """Teach the app your two kinds of kill: load a one tap and a spray kill. It tells which
    is which from the sound, then you pick the effects for each kind and nudge the timing with sliders.
    Preview shows the result straight away. The same settings are used for every kill in your real edits."""
    SLIDERS = [  # key, label, hint, min, max, unit, scale (slider value -> stored value)
        ("offset", "When the effect hits", "Slide left to hit earlier, right to hit later", -30, 50, " s", 0.01),
        ("length", "How long it lasts", "Longer = the effect lingers", 40, 250, "%", 0.01),
        ("strength", "How strong", "0 = off, 100 = normal, 200 = extreme", 0, 200, "%", 0.01),
        ("slow_amount", "Slow-mo amount", "How slow the kill gets", 0, 200, "%", 1),
        ("slow_len", "Slow-mo length", "How long the slow-mo lasts", 40, 250, "%", 0.01),
    ]

    REV_SLIDERS = [  # key, label, hint, min, max, scale (slider value -> stored value), label format
        ("start", "Rewind starts", "How long after the kill the footage keeps playing before it turns around",
         0, 35, 0.01, "{:.2f} s"),
        ("length", "Rewind length", "How much footage plays backwards", 10, 100, 0.01, "{:.2f} s"),
        ("snap", "Snap-back curve", "0 = steady rewind, 100 = starts slow and whips back at the end",
         0, 100, 1.0, "{:.0f}"),
        ("hold", "Pause at the turn", "A brief freeze where forward becomes backward", 0, 15, 0.01, "{:.2f} s"),
    ]

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.song = None                 # None = the built-in test beat
        self.slots = []                  # [{"path", "kill", "type"}] after the clips are checked
        self.cur = killtype.IDS[0]       # the kind of kill being edited
        self.loading = False             # True while sliders are set from code
        root = QHBoxLayout(self)

        left = QVBoxLayout()
        root.addLayout(left, 3)
        t1 = QLabel("<b>Step 1 - add your 2 clips</b><br>A one tap and a spray kill, one kill "
                    "per clip, in any order. The app listens to the gunshots to tell which is which.")
        t1.setWordWrap(True)
        left.addWidget(t1)
        row = QHBoxLayout()
        add = QPushButton("Add clips...")
        add.clicked.connect(self.pick_clips)
        clear = QPushButton("Clear")
        clear.clicked.connect(self.clear_clips)
        self.locked = [add, clear]       # greyed out while something is running
        row.addWidget(add)
        row.addWidget(clear)
        row.addStretch(1)
        left.addLayout(row)
        self.slot_rows = []
        for _ in range(2):
            r = QHBoxLayout()
            name = QLabel()
            name.setMinimumWidth(240)
            combo = QComboBox()
            combo.addItems([killtype.NAMES[i] for i in killtype.IDS])
            combo.setToolTip("Detected from the sound. Change it if the app got it wrong.")
            n = len(self.slot_rows)
            combo.activated.connect(lambda _, n=n: self.override(n))
            r.addWidget(name, 1)
            r.addWidget(combo)
            left.addLayout(r)
            self.slot_rows.append((name, combo))
        self.tuned = QLabel()
        self.tuned.setWordWrap(True)
        left.addWidget(self.tuned)
        left.addWidget(QLabel("Saved previews (double-click to play)"))
        self.saved = QListWidget()
        self.saved.itemDoubleClicked.connect(self.play)
        left.addWidget(self.saved, 1)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(2000)
        self.log.setFixedHeight(100)
        left.addWidget(self.log)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        left.addWidget(self.bar)

        right = QVBoxLayout()            # settings scroll, the buttons under them are always in view
        root.addLayout(right, 2)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        side = QVBoxLayout(body)
        side.setContentsMargins(4, 0, 10, 0)
        scroll.setWidget(body)
        right.addWidget(scroll, 1)
        mrow = QFormLayout()
        self.mode = QComboBox()
        self.mode.addItems([styles.MODE_NAMES[m] for m in styles.MODES])
        self.mode.setToolTip("Same switch as in the Edit tab")
        self.mode.activated.connect(lambda i: main.on_mode(i))
        mrow.addRow("Mode", self.mode)
        side.addLayout(mrow)
        self.energy_box = QWidget()
        el = QVBoxLayout(self.energy_box)
        el.setContentsMargins(0, 0, 0, 0)
        t2 = QLabel("<b>Step 2 - pick a kill and choose its effects</b>")
        el.addWidget(t2)
        self.kind = QComboBox()
        self.kind.addItems([killtype.NAMES[i] for i in killtype.IDS])
        self.kind.activated.connect(self.on_kind)
        el.addWidget(self.kind)
        self.kill_boxes, self.accent_boxes = {}, {}
        box = QGroupBox("Hit effects")
        grid = QGridLayout(box)
        for n, (ident, label, tip) in enumerate(styles.KILL_FX):
            c = QCheckBox(label.replace("&", "&&"))
            c.setToolTip(tip)
            c.toggled.connect(self.on_effects)
            grid.addWidget(c, n // 2, n % 2)
            self.kill_boxes[ident] = c
        el.addWidget(box)
        box = QGroupBox("Look after the hit")
        grid = QGridLayout(box)
        for n, (ident, label, tip) in enumerate(styles.ACCENT_FX):
            c = QCheckBox(label.replace("&", "&&"))
            c.setToolTip(tip)
            c.toggled.connect(self.on_effects)
            grid.addWidget(c, n // 2, n % 2)
            self.accent_boxes[ident] = c
        el.addWidget(box)
        el.addWidget(QLabel("<b>Step 3 - time it with the sliders</b>"))
        self.sliders, self.value_labels = {}, {}
        form = QFormLayout()
        for key, label, hint, lo, hi, unit, scale in self.SLIDERS:
            s = QSlider(Qt.Horizontal)
            s.setRange(lo, hi)
            s.setToolTip(hint)
            s.valueChanged.connect(lambda v, k=key: self.on_slider(k, v))
            v = QLabel()
            v.setMinimumWidth(60)
            line = QHBoxLayout()
            line.addWidget(s, 1)
            line.addWidget(v)
            form.addRow(label, line)
            self.sliders[key], self.value_labels[key] = s, v
        el.addLayout(form)
        reset = QPushButton("Reset this kill to the style's look")
        reset.clicked.connect(self.reset_kind)
        el.addWidget(reset)
        side.addWidget(self.energy_box)

        self.rev_box = QWidget()
        rl = QVBoxLayout(self.rev_box)
        rl.setContentsMargins(0, 0, 0, 0)
        rt = QLabel("<b>Step 2 - time the rewind</b><br>Each shot plays normally, then after the last kill it "
                    "sharply rewinds and cuts on the beat.")
        rt.setWordWrap(True)
        rl.addWidget(rt)
        self.rev_sliders, self.rev_labels = {}, {}
        rform = QFormLayout()
        for key, label, hint, lo, hi, scale, fmt in self.REV_SLIDERS:
            s = QSlider(Qt.Horizontal)
            s.setRange(lo, hi)
            s.setToolTip(hint)
            s.valueChanged.connect(lambda v, k=key: self.on_rev(k, v))
            v = QLabel()
            v.setMinimumWidth(60)
            line = QHBoxLayout()
            line.addWidget(s, 1)
            line.addWidget(v)
            rform.addRow(label, line)
            self.rev_sliders[key], self.rev_labels[key] = s, v
        rl.addLayout(rform)
        rreset = QPushButton("Reset reverse settings")
        rreset.clicked.connect(self.reset_rev)
        rl.addWidget(rreset)
        side.addWidget(self.rev_box)

        opts = QFormLayout()
        self.song_label = QLabel()
        self.song_label.setWordWrap(True)
        srow = QHBoxLayout()
        pick = QPushButton("Choose song...")
        pick.clicked.connect(self.pick_song)
        beat = QPushButton("Test beat")
        beat.setToolTip("Use the built-in generated 128 BPM track")
        beat.clicked.connect(lambda: self.set_song(None))
        srow.addWidget(pick)
        srow.addWidget(beat)
        self.ratio = QComboBox()
        self.ratio.addItems(render.SIZES)
        self.ratio.setToolTip(RATIO_TIP)
        self.ratio.currentTextChanged.connect(lambda t: main.ratio.setCurrentText(t))
        self.game = QCheckBox("Keep game sound")
        self.game.toggled.connect(lambda on: main.game.setChecked(on))
        self.start = QDoubleSpinBox()
        self.start.setRange(0, 900)
        self.start.setDecimals(1)
        self.start.setSuffix(" s")
        self.start.setSpecialValueText("Auto (first drop)")
        opts.addRow("Song", self.song_label)
        opts.addRow(srow)
        opts.addRow("Start song at", self.start)
        opts.addRow("Ratio", self.ratio)
        opts.addRow(self.game)
        side.addLayout(opts)
        side.addStretch(1)
        self.go = QPushButton("PREVIEW")
        self.go.setObjectName("go")
        self.go.setToolTip("Makes a quick half-size video of your 2 kills with these settings and plays it")
        self.go.clicked.connect(lambda: self.run(0.5))
        self.full = QPushButton("Make full-size demo")
        self.full.clicked.connect(lambda: self.run(1.0))
        self.cancel = QPushButton("Cancel")
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(main.stop)
        opener = QPushButton("Open demo folder")
        opener.clicked.connect(lambda: self.open_path(demo.demo_folder()))
        right.addWidget(self.go)
        brow = QHBoxLayout()
        for b in (self.full, opener, self.cancel):
            brow.addWidget(b)
        right.addLayout(brow)
        self.locked += [pick, beat, self.mode]
        self.set_song(None)
        self.show_slots()
        self.refresh()

    # ---- state shared with the Edit tab
    def refresh(self):
        m = self.main
        set_quietly(self.ratio, "setCurrentText", m.ratio.currentText())
        set_quietly(self.game, "setChecked", m.game.isChecked())
        set_quietly(self.mode, "setCurrentIndex", styles.MODES.index(m.fx["mode"]))
        rev = m.fx["mode"] == "reverse"
        self.energy_box.setVisible(not rev)
        self.rev_box.setVisible(rev)
        self.load_kind()
        self.load_rev()
        self.refresh_saved()
        cal = m.cfg.get("killtype_cal")
        self.tuned.setText("Kill detection is tuned to your clips - real edits use it automatically." if cal else
                           "Add both clips once and the app tunes its kill detection to your recordings.")

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh()

    # ---- clips
    def pick_clips(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Your 2 clips: one tap and a spray kill", "", VIDEO_FILTER)
        self.load_clips(files)

    def load_clips(self, files):
        if not files:
            return
        if len(files) > 2:
            self.say("Only the first 2 clips are used.")
        paths = files[:2]
        cfg = self.main.settings()

        def job(w):
            return demo.analyze(paths, cfg, w.progress.emit, w.log.emit, lambda: w.stop)

        def done(r):
            self.slots = r["slots"]
            self.tune(r["cal"])
            self.show_slots()
            self.refresh()
        self.work(job, done)

    def tune(self, cal):
        """Remember what tells a one tap from a spray in this person's recordings."""
        if cal:
            self.main.cfg["killtype_cal"] = cal
            common.save_cfg(self.main.cfg)

    def clear_clips(self):
        self.slots = []
        self.show_slots()

    def show_slots(self):
        for n, (name, combo) in enumerate(self.slot_rows):
            sl = self.slots[n] if n < len(self.slots) else None
            name.setText(Path(sl["path"]).name if sl else f"Clip {n + 1}: none yet")
            name.setEnabled(bool(sl))
            combo.setVisible(bool(sl))
            if sl:
                combo.setCurrentIndex(killtype.IDS.index(sl["type"]))
        self.update_buttons()

    def override(self, n):
        """The app guessed a clip wrong: the other clip must then be the other kind."""
        if n >= len(self.slots):
            return
        ids = killtype.IDS
        i = self.slot_rows[n][1].currentIndex()
        self.slots[n]["type"] = ids[i]
        if len(self.slots) == 2:
            self.slots[1 - n]["type"] = ids[1 - i]
            self.tune(killtype.calibrate([sl["kill"] for sl in self.slots], [sl["type"] for sl in self.slots]))
        self.show_slots()

    def update_buttons(self, busy=False):
        ok = bool(self.slots) and not busy
        self.go.setEnabled(ok)
        self.full.setEnabled(ok)

    # ---- the kill being edited
    def on_kind(self, i):
        self.cur = killtype.IDS[i]
        self.load_kind()

    def load_kind(self):
        t = styles.type_fx(self.main.fx, self.cur)
        self.loading = True
        for ident, c in self.kill_boxes.items():
            c.setChecked(ident in t["kill"])
        for ident, c in self.accent_boxes.items():
            c.setChecked(ident in t["accents"])
        for key, label, hint, lo, hi, unit, scale in self.SLIDERS:
            v = int(round(t[key] / scale)) if scale != 1 else int(t[key])
            self.sliders[key].setValue(v)
            self.show_value(key, v)
        self.loading = False

    def show_value(self, key, v):
        unit, scale = next((u, s) for k, _, _, _, _, u, s in self.SLIDERS if k == key)
        self.value_labels[key].setText(f"{v * scale:+.2f} s" if key == "offset" else
                                       f"{v}%" if scale == 1 else f"{int(round(v * scale * 100))}%")

    def put(self, **kw):
        """Change this kill type's own settings (everything else follows the style)."""
        fx = dict(self.main.fx)
        types = {k: dict(v) for k, v in fx.get("types", {}).items()}
        types.setdefault(self.cur, {}).update(kw)
        self.main.fx = dict(fx, types=types)
        self.main.refresh_style()

    def on_effects(self, _):
        if not self.loading:
            self.put(kill=[i for i, c in self.kill_boxes.items() if c.isChecked()],
                     accents=[i for i, c in self.accent_boxes.items() if c.isChecked()])

    def on_slider(self, key, v):
        self.show_value(key, v)
        if not self.loading:
            scale = next(s for k, _, _, _, _, _, s in self.SLIDERS if k == key)
            self.put(**{key: v * scale if scale != 1 else int(v)})

    def load_rev(self):
        r = styles.rev_fx(self.main.fx)
        self.loading = True
        for key, label, hint, lo, hi, scale, fmt in self.REV_SLIDERS:
            v = int(round(r[key] / scale))
            self.rev_sliders[key].setValue(v)
            self.rev_labels[key].setText(fmt.format(v * scale))
        self.loading = False

    def on_rev(self, key, v):
        _, _, _, _, _, scale, fmt = next(x for x in self.REV_SLIDERS if x[0] == key)
        self.rev_labels[key].setText(fmt.format(v * scale))
        if not self.loading:
            self.main.fx = dict(self.main.fx, rev=dict(self.main.fx.get("rev", {}), **{key: v * scale}))

    def reset_rev(self):
        self.main.fx = dict(self.main.fx, rev={})
        self.load_rev()

    def reset_kind(self):
        fx = dict(self.main.fx)
        fx["types"] = {k: v for k, v in fx.get("types", {}).items() if k != self.cur}
        self.main.fx = fx
        self.main.refresh_style()
        self.load_kind()

    # ---- song
    def set_song(self, f):
        self.song = f
        self.song_label.setText(Path(f).name if f else "Built-in test beat (128 BPM)")

    def pick_song(self):
        f, _ = QFileDialog.getOpenFileName(self, "Song for the demo", "", SONG_FILTER)
        if f:
            self.set_song(f)

    # ---- display
    def say(self, s):
        self.log.appendPlainText(s)

    def refresh_saved(self):
        self.saved.clear()
        folder = demo.demo_folder()
        for f in sorted(folder.glob("demo_*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)[:50]:
            it = QListWidgetItem(f.name)
            it.setData(Qt.UserRole, str(f))
            self.saved.addItem(it)

    def open_path(self, p):
        if not open_path(p):
            self.say(f"Couldn't open {p}")

    def play(self, it):
        self.open_path(it.data(Qt.UserRole))

    # ---- background work
    def work(self, job, done):
        self.main.launch(job, done, self)

    def run(self, scale):
        m = self.main
        cfg = m.settings()
        song, start, slots = self.song, self.start.value(), [dict(s) for s in self.slots]
        label = Path(song).stem if song else "testbeat"
        if song and not Path(song).is_file():
            return self.say("That song file is gone - choose it again.")
        out = str(demo.demo_folder() / demo.demo_name("full" if scale >= 1 else "preview", label,
                                                      cfg["fx"]["kill_offset"]))

        def job(w):
            return demo.run(cfg, song or demo.test_beat(), out, slots, start, scale,
                            w.progress.emit, w.log.emit, lambda: w.stop)

        def done(r):
            self.say(f"Saved: {r['out']}  ({r['length']:.1f} s)")
            self.refresh_saved()
            self.open_path(r["out"])

        self.work(job, done)

class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.cfg = common.load_cfg()
        self.song, self.worker, self.gpu_job = None, None, None
        self.export_dir = self.cfg.get("export_dir")             # where the export dialog opens
        self.export_name = self.cfg.get("export_name") or "edit.mp4"
        self.last_edit = None            # newest finished edit still waiting in the Edits folder
        self.extend_state = None
        self.extend_target = None
        self.scanned = {}      # clip path -> audio track it was scanned with
        self.setWindowTitle("FragForge")
        self.setAcceptDrops(True)
        self.resize(1180, 800)
        root = QWidget()
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.tabs.addTab(root, "Edit")
        lay = QHBoxLayout(root)

        left = QVBoxLayout()
        lay.addLayout(left, 3)
        top = QHBoxLayout()
        self.locked = []       # greyed out while something is running
        buttons = {}
        for text, fn, tip in (
                ("Choose song", self.pick_song, "The song the edit is cut to"),
                ("Add clips", self.pick_clips, "Recordings with your kills in them - or drag them into the window"),
                ("Remove", self.remove, "Take the selected clips off the list (Delete key)"),
                ("Extend edit", self.toggle_extend, "Add more kills to the end of an edit you already made")):
            b = buttons[text] = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            top.addWidget(b)
            self.locked.append(b)
        self.extend_btn = buttons["Extend edit"]
        buttons["Remove"].setShortcut("Del")
        left.addLayout(top)
        self.song_label = QLabel()
        self.song_label.setWordWrap(True)
        left.addWidget(self.song_label)
        out_row = QHBoxLayout()
        self.out_label = QLabel()
        self.out_label.setWordWrap(True)
        self.export_btn = QPushButton("Export...")
        self.export_btn.setToolTip("Save the edit that is still waiting in the Edits folder")
        self.export_btn.clicked.connect(self.export_last)
        change = QPushButton("Change...")
        change.setToolTip("Choose where finished edits are saved")
        change.clicked.connect(self.pick_output)
        opener = QPushButton("Open folder")
        opener.clicked.connect(lambda: open_path(self.export_dir if self.output_ready() else common.EDITS))
        out_row.addWidget(self.out_label, 1)
        for b in (self.export_btn, change, opener):
            out_row.addWidget(b)
        self.locked += [change, self.export_btn]
        left.addLayout(out_row)
        self.show_song()
        self.show_output()
        self.tree = ClipTree()
        self.tree.setHeaderLabels(["Clips and kills (drag to reorder)", "Info", "★"])
        self.tree.setColumnWidth(0, 380)
        self.tree.setColumnWidth(1, 220)
        self.tree.setDragDropMode(QAbstractItemView.InternalMove)
        self.tree.setIconSize(QSize(36, 44))
        self.tree.itemClicked.connect(self.toggle_star)
        left.addWidget(self.tree, 1)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(2000)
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
        self.ratio.setToolTip(RATIO_TIP)
        self.ratio.setCurrentText(self.cfg["ratio"])
        self.order = QComboBox()
        self.order.addItems(["Auto", "Chronological", "Manual"])
        self.order.setCurrentText(self.cfg["order"])
        self.intensity = QSlider(Qt.Horizontal)
        self.intensity.setRange(0, 100)
        self.intensity.setValue(self.cfg["intensity"])
        self.fx = self.load_fx(self.cfg.get("fx"), self.cfg.get("style"))
        self.fx_stash = {m: self.load_fx(f) for m, f in (self.cfg.get("fx_stash") or {}).items()
                         if m in styles.MODES and isinstance(f, dict)}      # the other mode's look, kept while away
        self.gpu = QComboBox()
        self.gpu.addItem("Auto")
        self.gpu.setToolTip("Which graphics card to use. Auto lets each part pick its best card.\n"
                            "A chosen card is used for video encoding and frame generation. The effects drawing "
                            "follows Windows' graphics setting for FragForge (Settings > Display > Graphics).")
        self.fill_gpus(gpus.list_gpus() if gpus.CACHE.exists() else [])
        if not gpus.CACHE.exists():            # first start: look the cards up in the background
            self.gpu_job = Worker(lambda w: gpus.list_gpus(True))
            self.gpu_job.done.connect(self.fill_gpus)
            self.gpu_job.start()
        self.mode = QComboBox()
        self.mode.addItems([styles.MODE_NAMES[m] for m in styles.MODES])
        self.mode.setCurrentIndex(styles.MODES.index(self.fx["mode"]))
        self.mode.setToolTip("High energy edit: slow-mo, effects and fast cuts on every kill.\n"
                             "Reverse edit: normal speed, then each shot sharply rewinds after the last kill, "
                             "before cutting to the next.")
        self.mode.activated.connect(self.on_mode)
        self.style = QComboBox()
        self.style.addItems(list(styles.PRESETS) + ["Custom", "Reverse edit"])
        self.style.setToolTip("Ready-made looks. Use Advanced to tweak effects, transitions and timing.")
        self.advanced = QPushButton("Advanced...")
        self.advanced.clicked.connect(self.open_advanced)
        self.refresh_style()
        self.style.activated.connect(self.pick_style)
        self.intensity.valueChanged.connect(lambda _: self.refresh_style())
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
        self.extension_metadata = QCheckBox("Embed extension data")
        self.extension_metadata.setChecked(self.cfg.get("extension_metadata", True))
        self.extension_metadata.setToolTip("Stores the song's location and your settings inside the MP4, so the edit can be "
                                           "extended later. No extra files.")
        form.addRow("Ratio", self.ratio)
        form.addRow("Order", self.order)
        form.addRow("Mode", self.mode)
        form.addRow("Graphics card", self.gpu)
        form.addRow("Style", self.style)
        form.addRow("Effects", self.intensity)
        form.addRow(self.advanced)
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
        self.cancel.clicked.connect(self.stop)
        self.locked += [self.scan_btn, self.go, self.tree, self.advanced, self.mode]
        for b in (self.scan_btn, self.go, self.cancel):
            side.addWidget(b)
        if not common.tool("ffmpeg"):
            self.say("FFmpeg is missing from the bin folder. Run build.bat again.")
        self.demo = DemoTab(self)
        self.tabs.addTab(self.demo, "Demo")

    # ---- files
    def say(self, s):
        self.log.appendPlainText(s)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        files = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if self.running():
            return self.say("Wait for the current job to finish, then drop the files again.")
        if self.tabs.currentWidget() is self.demo:
            songs = [f for f in files if Path(f).suffix.lower() in AUDIO_EXT]
            if songs:
                self.demo.set_song(songs[-1])
            self.demo.load_clips([f for f in files if f not in songs and Path(f).is_file()])
        else:
            self.add_files(files)

    def add_files(self, files):
        have = {os.path.normcase(os.path.abspath(p)) for p in self.clips()}
        new = []
        for f in files:
            key = os.path.normcase(os.path.abspath(f))
            if not Path(f).is_file() or key in have:
                continue
            if Path(f).suffix.lower() in AUDIO_EXT:
                self.set_song(f)
                continue
            have.add(key)
            new.append(f)
        if not new:
            return

        def check(f):
            """A clip is anything FFmpeg finds a video stream in, whatever its extension."""
            try:
                common.probe(f)
            except Exception as e:
                return str(e) or type(e).__name__

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            with ThreadPoolExecutor(8) as ex:
                errors = list(ex.map(check, new))
        finally:
            QApplication.restoreOverrideCursor()
        for f, error in zip(new, errors):
            if error:
                self.say(f"Skipped {Path(f).name}: not a readable video ({error})")
                continue
            it = QTreeWidgetItem([Path(f).name, "not scanned"])
            it.setData(0, Qt.UserRole, f)
            it.setToolTip(0, f)
            it.setFlags((it.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsDropEnabled)
            it.setCheckState(0, Qt.Checked)
            self.tree.addTopLevelItem(it)

    def set_song(self, f):
        if self.extend_target and f != self.song:
            self.stop_extending()      # an edit can only be extended with its own song
        self.song = f
        self.show_song()

    def show_song(self):
        text = f"Song: {Path(self.song).name}" if self.song else \
            "Add a song and some clips to start. You can drag files straight into this window."
        if self.extend_target:
            text += f"  -  extending {self.extend_target.name}"
        self.song_label.setText(text)
        self.extend_btn.setText("Stop extending" if self.extend_target else "Extend edit")

    def pick_song(self):
        # an MP4 chosen here is the song; added any other way it is a clip
        f, _ = QFileDialog.getOpenFileName(self, "Song", "", SONG_FILTER)
        if f:
            self.set_song(f)

    def pick_clips(self):
        f, _ = QFileDialog.getOpenFileNames(self, "Clips", "", VIDEO_FILTER)
        self.add_files(f)

    def in_edits(self):
        """True if edits are saved in the app's own Edits folder, so nothing has to be moved."""
        return self.output_ready() and Path(self.export_dir).resolve() == common.EDITS.resolve()

    def show_output(self):
        if self.last_edit is None and not self.in_edits():     # one left from last time can still go out
            waiting = sorted(common.EDITS.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
            self.last_edit = str(waiting[-1]) if waiting else None
        text = f"Finished edits go to {self.export_dir}" if self.output_ready() else \
            "You'll be asked once where to save finished edits."
        if self.last_edit:
            text += f"\nNot exported yet: {Path(self.last_edit).name}"
        self.out_label.setText(text)
        self.export_btn.setVisible(bool(self.last_edit))

    def export_last(self):
        if self.last_edit and Path(self.last_edit).is_file():
            return self.export_edit(self.last_edit, ask=True)
        self.last_edit = None
        self.show_output()

    def output_ready(self):
        return bool(self.export_dir and Path(self.export_dir).is_dir())

    def save_output(self, path):
        self.export_dir, self.export_name = str(path.parent), path.name
        self.cfg.update(export_dir=self.export_dir, export_name=self.export_name)
        common.save_cfg(self.cfg)
        self.show_output()

    def pick_output(self):
        """Choose the folder and base name for finished edits. -> False if cancelled."""
        start = Path(self.export_dir) if self.output_ready() else \
            (Path(self.song).parent if self.song else Path.home())
        # an existing file is never replaced (the next edit becomes "edit (2)"), so no overwrite question
        f, _ = QFileDialog.getSaveFileName(self, "Where should finished edits be saved?",
                                           str(start / self.export_name), "MP4 (*.mp4)",
                                           options=QFileDialog.DontConfirmOverwrite)
        if f:
            self.save_output(Path(f).with_suffix(".mp4"))
        return bool(f)

    def ensure_output(self):
        """Ask for the output location before a run starts, unless it is already set."""
        if self.output_ready() or self.pick_output():
            return True
        self.say("Pick where to save the edit first (it's only asked once).")
        return False

    def export_edit(self, src, ask=False):
        """Move a finished edit to the output location. No dialog unless ask=True or the location is gone;
        cancelling that dialog leaves the edit in the Edits folder."""
        if ask or not self.output_ready():
            start = Path(self.export_dir) if self.output_ready() else \
                (Path(self.song).parent if self.song else Path.home())
            name = common.unique_path(start / self.export_name).name
            f, _ = QFileDialog.getSaveFileName(self, "Export edit", str(start / name), "MP4 (*.mp4)")
            if not f:
                return self.say(f"Not exported. It's kept in {src} - press Export... when you want it.")
            dst = Path(f).with_suffix(".mp4")
            inputs = {os.path.normcase(os.path.abspath(p)) for p in [self.song, *self.clips()] if p}
            if os.path.normcase(os.path.abspath(dst)) in inputs:
                self.say("That file is one of your inputs - pick another name.")
                return self.export_edit(src, ask=True)
            if not self.output_ready():
                self.save_output(dst)
        elif self.in_edits():
            self.last_edit = None
            self.show_output()
            return self.say(f"Saved: {src}")
        else:
            dst = common.unique_path(Path(self.export_dir) / self.export_name)
        if os.path.normcase(os.path.abspath(dst)) == os.path.normcase(os.path.abspath(src)):
            return self.say(f"Saved: {dst}")

        def job(w):
            w.log.emit(f"Exporting to {dst}...")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.unlink(missing_ok=True)       # the dialog already asked before replacing it
            shutil.move(src, dst)             # a rename on the same drive, a copy across drives
            Path(str(dst) + ".fragforge.json").unlink(missing_ok=True)
            return str(dst)

        def done(path):
            self.last_edit = None
            self.show_output()
            self.say(f"Exported: {path}")

        self.launch(job, done)

    # ---- extending an earlier edit
    def toggle_extend(self):
        self.stop_extending() if self.extend_target else self.pick_extend()

    def stop_extending(self):
        self.extend_state = self.extend_target = None
        self.show_song()

    def pick_extend(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a FragForge edit to extend", "",
                                               "MP4 video (*.mp4)")
        if not path:
            return
        try:
            state = common.read_meta(path)
            if not state:
                raise ValueError("It has no FragForge extension data.")
            if not state.get("song") or not Path(state["song"]).is_file():
                raise ValueError("The original music file is missing.")
            if not Path(path).is_file() or not state.get("last_end"):
                raise ValueError("The edit or its saved extension point is missing.")
        except Exception as e:
            return self.say(f"Can't extend this file: {e} Only edits made with 'Embed extension data' on can be extended.")
        self.extend_target = Path(path)
        self.extend_state = state
        self.song = state["song"]
        self.show_song()
        saved = state.get("cfg", {})
        self.ratio.setCurrentText(saved.get("ratio", self.ratio.currentText()))
        self.order.setCurrentText(saved.get("order", self.order.currentText()))
        self.intensity.setValue(int(saved.get("intensity", self.intensity.value())))
        self.game.setChecked(bool(saved.get("game_audio", self.game.isChecked())))
        self.voice.setChecked(bool(saved.get("remove_voice", self.voice.isChecked())))
        self.track.setValue(int(saved.get("audio_track", self.track.value())))
        if isinstance(saved.get("fx"), dict):       # carry on with the look the edit was made with
            fx = styles.normalize(saved["fx"])
            if fx["mode"] != self.fx["mode"]:
                self.fx_stash[self.fx["mode"]] = self.fx
            self.fx = fx
            self.show_mode()
        self.say("Edit loaded. Add more clips, scan them, then click MAKE EDIT. Only the new section will be rendered.")

    def items(self):
        return [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]

    def clips(self):
        return [i.data(0, Qt.UserRole) for i in self.items()]

    def remove(self):
        picked = [it for it in self.tree.selectedItems() if it.parent() is None]
        if not picked:
            return self.say("Select a clip in the list first. To leave out a single kill, untick it.")
        for it in picked:
            self.scanned.pop(it.data(0, Qt.UserRole), None)
            self.tree.takeTopLevelItem(self.tree.indexOfTopLevelItem(it))

    def toggle_star(self, it, col):
        m = it.data(0, Qt.UserRole + 1)
        if col == 2 and m is not None:
            star = it.text(2) != "★"
            it.setText(2, "★" if star else "☆")

    def fill_gpus(self, found):
        """List the graphics cards, keeping the saved choice (it stays selected even if the list is empty)."""
        now = self.gpu.currentText()
        keep = now if now != "Auto" else self.cfg.get("gpu") or "Auto"
        self.gpu.clear()
        self.gpu.addItems(["Auto"] + [g["name"] for g in found or []])
        if self.gpu.findText(keep) < 0:
            self.gpu.addItem(keep)
        self.gpu.setCurrentText(keep)

    @staticmethod
    def load_fx(fx, style=None):
        """Saved look -> a valid one. One saved as an unchanged preset follows that preset as it is now."""
        fx = styles.normalize(fx)
        if style in styles.PRESETS and fx["mode"] == "energy":
            fx = dict(styles.normalize(styles.PRESETS[style]["fx"]), types=fx["types"], rev=fx["rev"])
        if fx["mode"] == "reverse" and fx["transitions"] == ["blur_dip"]:
            fx["transitions"] = ["glitch_cut"]       # reverse edit no longer uses the blur transition
        return fx

    def refresh_style(self):
        """Show which preset the current settings equal ('Custom' if none)."""
        name = "Reverse edit" if self.fx["mode"] == "reverse" else \
            styles.matching_preset(self.intensity.value(), self.fx)
        set_quietly(self.style, "setCurrentText", name)
        self.style.setEnabled(self.fx["mode"] != "reverse")     # reverse has its own look: tune it in Demo

    def on_mode(self, i):
        """Switch between the high energy edit and the reverse edit; each keeps its own look."""
        new = styles.MODES[i]
        if new == self.fx["mode"]:
            return
        self.fx_stash[self.fx["mode"]] = self.fx
        self.fx = self.fx_stash.get(new) or styles.normalize(
            styles.REVERSE_FX if new == "reverse" else styles.PRESETS[styles.DEFAULT_STYLE]["fx"])
        self.fx = dict(self.fx, mode=new)
        self.show_mode()

    def show_mode(self):
        self.mode.setCurrentIndex(styles.MODES.index(self.fx["mode"]))
        self.refresh_style()
        if hasattr(self, "demo"):
            self.demo.refresh()

    def pick_style(self, _):
        name = self.style.currentText()
        if name in styles.PRESETS:
            self.fx = dict(styles.normalize(styles.PRESETS[name]["fx"]), types=self.fx.get("types", {}),
                           rev=self.fx.get("rev", {}), mode="energy")
            self.intensity.setValue(styles.PRESETS[name]["intensity"])
        elif name == "Reverse edit":
            return self.on_mode(styles.MODES.index("reverse"))
        self.refresh_style()

    def open_advanced(self):
        dlg = Advanced(self, self.fx, self.intensity.value(), [*self.clips()[:1], demo.CLIP])
        if dlg.exec():
            self.fx = dict(dlg.values(), types=self.fx.get("types", {}), mode=self.fx["mode"],
                           rev=self.fx.get("rev", {}))   # keep the per-kill-type and reverse tweaks
            self.intensity.setValue(dlg.intensity)
            self.refresh_style()

    def settings(self):
        self.cfg.update(ratio=self.ratio.currentText(), order=self.order.currentText(),
                        style=self.style.currentText(), fx=self.fx,
                        fx_stash={**self.fx_stash, self.fx["mode"]: self.fx},
                        intensity=self.intensity.value(), game_audio=self.game.isChecked(),
                        remove_voice=self.voice.isChecked(),
                        audio_track=self.track.value(),
                        extension_metadata=self.extension_metadata.isChecked(),
                        gpu=self.gpu.currentText())
        common.save_cfg(self.cfg)
        return dict(self.cfg)

    # ---- work
    def running(self):
        return bool(self.worker and self.worker.isRunning())

    def stop(self):
        if self.running():
            self.worker.stop = True
            for b in (self.cancel, self.demo.cancel):
                b.setEnabled(False)

    def busy(self, on):
        """One job runs at a time, so both tabs are locked together."""
        for w in [*self.locked, *self.demo.locked]:
            w.setEnabled(not on)
        for b in (self.cancel, self.demo.cancel):
            b.setEnabled(on)
        self.demo.update_buttons(on)

    def launch(self, fn, done, tab=None):
        """Run fn(worker) in the background, showing its log and progress on the given tab."""
        tab = tab or self
        self.busy(True)
        tab.bar.setValue(0)
        w = self.worker = Worker(fn)
        w.progress.connect(lambda f: tab.bar.setValue(int(f * 1000)))
        w.log.connect(tab.say)

        def end(call):
            w.wait()             # the thread is just finishing; a follow-up job may start right away
            self.busy(False)
            call()
            if not self.running():
                QApplication.alert(self)      # flashes the taskbar button if the window isn't in front

        def failed(msg):
            tab.bar.setValue(0)
            tab.say("Stopped: " + msg)

        w.failed.connect(lambda msg: end(lambda: failed(msg)))
        w.done.connect(lambda r: end(lambda: done(r)))
        w.start()

    def start_scan(self, then_render):
        if not self.clips():
            return self.say("Add some clips first.")
        cfg = self.settings()
        todo = [p for p in self.clips() if p not in self.scanned or self.scanned[p] != cfg["audio_track"]]
        if not todo:
            return self.render_now() if then_render else self.say("Everything is already scanned.")

        def job(w):
            out, failed = {}, []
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
                    failed.append(p)
            return out, failed

        def done(result):
            res, failed = result
            for it in self.items():
                p = it.data(0, Qt.UserRole)
                if p in failed:
                    it.setText(1, "couldn't be scanned")
                if p not in res:
                    continue
                info, moms = res[p]
                # a rescan (other audio track) keeps your ticks and stars: same kill, nearly the same time
                old = [(c.data(0, Qt.UserRole + 1)["kills"][0]["t"], c.checkState(0), c.text(2))
                       for c in it.takeChildren()]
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
                    was = next((o for o in old if abs(o[0] - t) < 0.5), None)
                    c.setCheckState(0, was[1] if was else Qt.Checked)
                    if was:
                        c.setText(2, was[2])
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
        if not Path(self.song).is_file():
            return self.say("The song file is gone - choose it again.")
        if not self.clips():
            return self.say("Add some clips first.")
        if not (self.extend_state and self.extend_target) and not self.ensure_output():
            return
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
        if not moms and any(it.childCount() for it in self.items()):
            return self.say("Every kill is unticked - tick at least one.")
        if not moms:
            return self.say("No kills found. Your team icon must be visible at the bottom middle of the recording.")
        extending = bool(self.extend_state and self.extend_target)
        if extending:       # the new section has to fit onto the old one
            cfg["ratio"] = self.extend_state.get("cfg", {}).get("ratio", cfg["ratio"])
        # a new edit is made in the Edits folder and exported at the end; extending writes to that edit
        out = str(self.extend_target) if extending else \
            str(common.unique_path(common.EDITS / Path(self.export_name).with_suffix(".mp4").name))
        state = dict(self.extend_state) if extending else None
        song = self.song
        embed = cfg.get("extension_metadata", True)

        def job(w):
            w.log.emit("Listening to the song...")
            mus = music.analyze(song)
            w.log.emit(f"{mus['bpm']:.0f} BPM, {len(mus['drops'])} drops found")
            start_time = float(state["last_end"]) if extending else 0.0
            p = plan.build(moms, mus, cfg["order"], start_time=start_time, fx=cfg["fx"],
                           cal=cfg.get("killtype_cal"))
            # only what "Extend edit" needs - the file may be shared, so no folders of yours in it
            slim = {key: cfg[key] for key in ("ratio", "order", "intensity", "fx", "game_audio", "remove_voice",
                                              "audio_track")}
            meta = {"song": song, "last_end": p["segments"][-1]["end"], "cfg": slim} if embed else None
            if extending:
                chunk = str(common.TEMP / (Path(out).stem + ".append.mp4"))
                w.log.emit("Rendering only the new section...")
                render.render(p, song, chunk, cfg, w.progress.emit, w.log.emit, lambda: w.stop)
                w.log.emit("Appending new section to the existing edit...")
                concat_list = common.TEMP / (Path(out).stem + ".concat.txt")
                combined = common.TEMP / (Path(out).stem + ".combined.mp4")
                try:
                    def ffquote(value):
                        return str(Path(value).resolve()).replace("\\", "/").replace("'", "'\\''")
                    concat_list.write_text("ffconcat version 1.0\n" +
                                           f"file '{ffquote(out)}'\nfile '{ffquote(chunk)}'\n",
                                           encoding="utf-8")
                    r = common.run([common.tool("ffmpeg"), "-y", "-v", "error", "-f", "concat",
                                    "-safe", "0", "-i", str(concat_list), "-c", "copy",
                                    "-map_metadata", "-1", *common.meta_args(meta), str(combined)])
                    if r.returncode:
                        raise RuntimeError(r.stderr.decode(errors="ignore")[-700:])
                    shutil.move(combined, out)        # TEMP can be on another drive
                finally:
                    concat_list.unlink(missing_ok=True)
                    Path(chunk).unlink(missing_ok=True)
                    combined.unlink(missing_ok=True)
            else:
                render.render(p, song, out, cfg, w.progress.emit, w.log.emit, lambda: w.stop, metadata=meta)
            return {"out": out, "unused": p["unused"]}

        def done(result):
            # the data now lives inside the MP4; an old sidecar next to it would only be stale
            Path(result["out"] + ".fragforge.json").unlink(missing_ok=True)
            self.stop_extending()
            if extending:
                self.say(f"Extended: {result['out']}")
            if result["unused"]:
                self.say(f"The song ended before these {len(result['unused'])} video(s) were used at all:")
                for p in result["unused"]:
                    self.say("  " + Path(p).name)
            if not extending:
                self.last_edit = result["out"]
                self.show_output()
                self.export_edit(result["out"])

        self.launch(job, done)

    def closeEvent(self, e):
        self.settings()           # remembers sliders and looks changed since the last run
        if self.running():
            self.worker.stop = True
        for w in (self.worker, self.gpu_job):
            if w and w.isRunning():
                w.wait(15000)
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
