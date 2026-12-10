"""Separator – main window.

The interface is one HTML page (web/index.html) shown in a native Mac window by pywebview.
JavaScript calls the methods of the Api class below (window.pywebview.api.<method>), which hand
the work to the engine (fx_core). Long work (a run, an analysis) runs in a background thread;
the page asks for progress with poll() a few times per second.

Falls back to the simple Tk window (gui.py) when pywebview is missing.
"""

import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter

HERE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import config  # noqa: E402
import edition  # noqa: E402
import fx_core  # noqa: E402
import player  # noqa: E402
import updater  # noqa: E402

# Raise with every release (also VERSION at the top of the repository and the footer in index.html).
VERSION = "1.5"
REPO = "dmajorsound/Separator"

# The user's settings, the track filter per source folder and the window size live here.
APP_DIR = os.path.expanduser("~/Library/Application Support/Separator")
SETTINGS = os.path.join(APP_DIR, "settings.json")


def load_settings():
    """The saved settings, or {} on the first start (or when the file is damaged)."""
    try:
        with open(SETTINGS, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_settings(d):
    """Save the settings. A failure (full disk, no permission) is ignored: the app keeps working."""
    try:
        os.makedirs(APP_DIR, exist_ok=True)
        with open(SETTINGS, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def _words(text):
    """A comma or semicolon separated list from the window -> list of trimmed words."""
    return [w.strip() for w in str(text).replace(";", ",").split(",") if w.strip()]


class Api:
    """Everything the web page can call. Every public method returns plain JSON-able data."""

    def __init__(self):
        self._window = None
        self._upd = {}
        self._dl = updater.Download()
        self._settings = load_settings()
        self._lock = threading.Lock()

        # Events for the page (log lines, take started/done …), numbered so poll() sends each once.
        self._events = []  # (seq, kind, data)
        self._seq = 0

        # The latest track view (from a run), numbered the same way.
        self._view = None
        self._view_seq = 0

        # Run state; the models are loaded on first use and then kept for the whole session.
        self._running = False
        self._stop_flag = False
        self._analyzer = None

        # Progress, for the remaining-time display.
        self._t_start = None
        self._n_total = 0
        self._n_done = 0
        self._secs_done = 0.0
        self._durs = {}  # relative path -> duration of each take in the list
        self._player = player.Player()
        self._player.device_name = self._settings.get("audio_device", "")  # "" = system default

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _push(self, kind, data):
        """Queue an event for the page. Old events are dropped so memory stays small on long runs."""
        with self._lock:
            self._seq += 1
            self._events.append((self._seq, kind, data))
            if len(self._events) > 5000:
                self._events = self._events[-2000:]

    def _set_view(self, v):
        """Replace the track view the page shows during a run."""
        with self._lock:
            self._view = v
            self._view_seq += 1

    def _apply_filter(self, f):
        """Write the track filter from the panel into config."""
        if not f:
            return
        config.KEEP_TRACKS = [w.lower() for w in _words(f.get("keep", ""))]
        config.IGNORE_TRACKS = [w.lower() for w in _words(f.get("drop", ""))]
        if f.get("unknown") in ("fallback", "keep", "drop"):
            config.UNKNOWN_TRACKS = f["unknown"]

    def _load_models(self):
        """Load the AI models once per app session (takes a few seconds the first time)."""
        if self._analyzer is None:
            self._push("log", "Loading AI models … (first time only, takes a moment)")
            self._analyzer = fx_core.Analyzer(log=lambda m: self._push("log", m))
        return self._analyzer

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def init(self):
        """Everything the page needs at start: version, edition, saved settings, track filter."""
        s = self._settings
        mode = s.get("mode", "library")
        if mode not in edition.FEATURES:
            mode = edition.FEATURES[0]
        return {
            "version": VERSION,
            "edition": {"key": edition.KEY, "name": edition.NAME, "features": edition.FEATURES},
            "src": s.get("src", ""),
            "dst": s.get("dst", ""),
            "items": [p for p in s.get("items", []) if os.path.isfile(p)],
            "opts": {
                "creator": s.get("creator", config.CREATOR_ID),
                "fmt": s.get("fmt", "wav"),
                "min_s": s.get("min_s", config.MIN_FILE_S),
                "max_s": s.get("max_s", config.MAX_FILE_S),
                "test": s.get("test", True),
                "theme": s.get("theme", "dark"),
                "audio_device": s.get("audio_device", ""),
                "mode": mode,
                "min_level": s.get("min_level", config.MIN_LEVEL_DBFS),
                "vocal": s.get("vocal", config.VOCAL_MODE),
                "gap_s": s.get("gap_s", config.GAP_S),
                "group": s.get("group", config.GROUP_BY_CAT),
                "bundle": s.get("bundle", config.BUNDLE_AFTER_RUN),
                "wild": s.get("wild", config.WILD_CONTINUOUS),
                "diag": s.get("diag", config.DIAGNOSTICS),
                "siblings": s.get("siblings", config.USE_SIBLINGS),
            },
            "filter": self.project_filter(s.get("src", "")),
            "wavpack": bool(fx_core.wavpack_bin()),
        }

    def project_filter(self, src):
        """The track filter saved for this source folder (or the defaults from config)."""
        p = self._settings.get("projects", {}).get(os.path.abspath(src) if src else "", {})
        return {
            "keep": p.get("keep", ", ".join(config.KEEP_TRACKS)),
            "drop": p.get("drop", ", ".join(config.IGNORE_TRACKS)),
            "unknown": p.get("unknown", config.UNKNOWN_TRACKS),
            "sort_ucs": p.get("sort_ucs", False),
            "split": p.get("split", False),
        }

    def save(self, src, dst, opts, flt, items=None):
        """Save the window's settings, and the track filter for this source folder."""
        s = self._settings
        s.update({"src": src, "dst": dst, "items": list(items or [])})
        for k in (
            "creator",
            "fmt",
            "min_s",
            "max_s",
            "test",
            "theme",
            "gap_s",
            "group",
            "bundle",
            "wild",
            "min_level",
            "vocal",
            "mode",
            "diag",
            "siblings",
        ):
            if k in opts:
                s[k] = opts[k]
        if src and flt is not None:
            s.setdefault("projects", {})[os.path.abspath(src)] = flt
        save_settings(s)
        return True

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    def pick_folder(self, title=""):
        """Native folder dialog; returns the folder or "" when cancelled."""
        import webview

        kind = getattr(getattr(webview, "FileDialog", None), "FOLDER", None)
        if kind is None:
            kind = webview.FOLDER_DIALOG
        r = self._window.create_file_dialog(kind)
        if not r:
            return ""
        return r[0] if isinstance(r, (list, tuple)) else r

    def list_files(self, src, dst, items=None, mode=None):
        """The take list: one summary per file, with its status from the done list.

        items: explicit absolute file paths (from drag and drop); None = the whole source folder.
        """
        if items:
            files = [p for p in items if os.path.isfile(p)]
            if not files:
                return {"ok": False, "msg": "The dropped files are no longer there."}
            src = fx_core.common_root(files)
        else:
            if not src or not os.path.isdir(src):
                return {"ok": False, "msg": "Source folder not found"}
            src = os.path.abspath(src)
            files = fx_core.find_files(src, dst or os.path.join(src, "\0"))
        if mode in ("library", "dx"):
            config.MODE = mode
        done = fx_core.read_done(dst) if dst and os.path.isdir(dst) else {}
        out, sr, bits, total = [], Counter(), Counter(), 0.0
        for p in files:
            try:
                d = fx_core.file_summary(p, src)
            except Exception as ex:
                d = {"rel": os.path.relpath(p, src), "dur": 0, "tracks": [], "error": str(ex)}
            st = done.get(d["rel"])
            d["status"], d["count"] = st if st else ("error" if d.get("error") else "open", 0)
            total += d.get("dur", 0)
            if d.get("sr"):
                sr[d["sr"]] += 1
                bits[d["bits"]] += 1
            self._durs[d["rel"]] = d.get("dur", 0)
            out.append(d)
        name = os.path.basename(src.rstrip("/")) or src
        if items:
            name = f"{len(files)} dropped file{'s' if len(files) != 1 else ''}"
        return {
            "ok": True,
            "files": out,
            "total_s": total,
            "src": src,
            "sr": sr.most_common(1)[0][0] if sr else 0,
            "bits": bits.most_common(1)[0][0] if bits else 0,
            "name": name,
        }

    def expand_drop(self, paths, dst=None):
        """Dropped files/folders -> WAV/BWF files; also counts what was skipped"""
        files = fx_core.expand_paths(paths or [], dst)
        return {
            "files": files,
            "skipped": sum(
                1 for p in paths or [] if os.path.isfile(p) and not fx_core.is_audio(os.path.basename(p))
            ),
        }

    def _on_drop(self, e):
        """Native drop handler: pywebview gives the full paths of dropped files, the page cannot."""
        try:
            fl = (e.get("dataTransfer") or {}).get("files") or []
            paths = [f.get("pywebviewFullPath") for f in fl if f.get("pywebviewFullPath")]
        except Exception:
            paths = []
        if self._window is not None:
            self._window.evaluate_js("window.onDropPaths && window.onDropPaths(%s)" % json.dumps(paths))

    def scan_tracks(self, src, flt, items=None):
        """All track names in the source with their count and filter verdict (track filter panel)."""
        self._apply_filter(flt)
        n, counts = fx_core.scan_tracks(src, files=items or None)
        rows = []
        for name, c in counts:
            cls = "keep" if name.startswith("(") else fx_core.classify_track(name)
            rows.append({"name": name, "count": c, "cls": cls})
        return {"files": n, "rows": rows}

    # ------------------------------------------------------------------
    # Track view
    # ------------------------------------------------------------------

    def preview(self, src, rel, flt):
        """Track view of one take without analysis (waveforms only, fast)."""
        self._apply_filter(flt)
        try:
            v = fx_core.preview(os.path.join(src, rel), None, rel)
        except Exception as ex:
            return {"error": str(ex)}
        return v

    def analyse_preview(self, src, rel, flt, opts=None):
        """Analyse one take (cuts and sound regions) and show it, without writing anything."""
        self._apply_filter(flt)
        if opts:
            config.MIN_FILE_S = max(config.MIN_SEGMENT_S, float(opts.get("min_s", config.MIN_FILE_S)))
            config.MAX_FILE_S = max(0.0, float(opts.get("max_s", config.MAX_FILE_S)))
            config.GAP_S = max(0.0, float(opts.get("gap_s", config.GAP_S)))
            config.GROUP_BY_CAT = bool(opts.get("group", True))
            config.WILD_CONTINUOUS = bool(opts.get("wild", True))
            config.DIAGNOSTICS = bool(opts.get("diag", False))
            config.USE_SIBLINGS = bool(opts.get("siblings", True))
            if opts.get("mode") in ("library", "dx"):
                config.MODE = opts["mode"]
            config.MIN_LEVEL_DBFS = float(opts.get("min_level", config.MIN_LEVEL_DBFS))
            if opts.get("vocal") in ("keep", "cut"):
                config.VOCAL_MODE = opts["vocal"]
        try:
            return fx_core.preview(os.path.join(src, rel), self._load_models(), rel)
        except Exception as ex:
            return {"error": str(ex)}

    def open_url(self, url):
        """Open a web page in the default browser (https only)."""
        if str(url).startswith("https://"):
            subprocess.run(["open", url])
        return True

    # ---------- Updates (see updater.py) ----------
    def check_update(self):
        """Newer release on GitHub? {"latest", "url", "asset", "folder"}; {} when not or offline.
        SEPARATOR_UPD=x.y shows the note for testing (SEPARATOR_UPD_ASSET: an installer address)."""
        if os.environ.get("SEPARATOR_UPD"):
            u = {
                "latest": os.environ["SEPARATOR_UPD"],
                "url": f"https://github.com/{REPO}/releases/latest",
                "asset": os.environ.get("SEPARATOR_UPD_ASSET", ""),
            }
        else:
            u = updater.check(VERSION)
        self._upd = u
        if u:
            u["folder"] = self.update_folder()
        return u

    def update_folder(self):
        """The folder updates are downloaded to (chosen in the menu, else ~/Downloads)."""
        f = load_settings().get("update_folder", "")
        return f if f and os.path.isdir(f) else updater.default_folder()

    def update_pick_folder(self):
        """Let the user choose the download folder; it is saved for next time."""
        f = self.pick_folder("Separator: choose where updates are downloaded to")
        if f:
            d = load_settings()
            d["update_folder"] = f
            save_settings(d)
        return self.update_folder()

    def update_download(self, install=True):
        """Start downloading the new installer; install=True opens it when it is there."""
        asset = (getattr(self, "_upd", None) or {}).get("asset")
        if not asset:
            return False
        return self._dl.start(asset, self.update_folder(), install=bool(install))

    def update_state(self):
        """Download progress for the footer."""
        return self._dl.snapshot()

    def update_install(self):
        """Open the downloaded installer."""
        return updater.open_installer(self._dl.snapshot()["path"])

    def update_reveal(self):
        """Show the downloaded installer in the Finder."""
        return updater.reveal(self._dl.snapshot()["path"])

    def open_folder(self, path):
        """Open a folder in the Finder (e.g. the destination after a run)."""
        if path and os.path.isdir(path):
            subprocess.run(["open", path])
        return True

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def start(self, src, dst, opts, flt, only=None, items=None):
        """Check the folders and start a run in the background.

        only   relative paths of the selected takes ("Convert N selected"); None = all
        items  dropped files instead of a source folder
        """
        if self._running:
            return {"ok": False, "msg": "Already running"}
        if items:
            items = [p for p in items if os.path.isfile(p)]
            src = fx_core.common_root(items) if items else src
        if not os.path.isdir(src or ""):
            return {"ok": False, "msg": "Please choose a source folder or drop audio files."}
        if not dst:
            return {"ok": False, "msg": "Please choose a destination folder."}
        if os.path.abspath(dst) == os.path.abspath(src):
            return {"ok": False, "msg": "The destination can't be the source folder."}
        if opts.get("fmt") == "wavpack" and not fx_core.wavpack_bin():
            return {"ok": False, "msg": "WavPack is missing from this build – please choose WAV."}
        self.save(src, dst, opts, flt, items)
        self._running, self._stop_flag = True, False
        self._t_start, self._n_done, self._secs_done = time.time(), 0, 0.0
        threading.Thread(target=self._work, args=(src, dst, opts, flt, only, items), daemon=True).start()
        return {"ok": True}

    def _on_event(self, kind, data):
        """Engine event -> page event; keeps the counters for the remaining time up to date."""
        if kind == "view":
            self._set_view(data)
            return
        if kind == "start":
            self._n_total = data["n"]
        if kind in ("done", "skip"):
            self._n_done = data["i"]
            if kind == "done":
                self._secs_done += self._durs.get(data["rel"], 0)
        self._push(kind, data)

    def _work(self, src, dst, opts, flt, only, items=None):
        """The run itself (background thread): the window's settings go to the engine."""
        try:
            self._load_models()
            config.DIAGNOSTICS = bool(opts.get("diag", False))
            config.USE_SIBLINGS = bool(opts.get("siblings", True))
            fx_core.run(
                src,
                dst,
                creator=(opts.get("creator") or config.CREATOR_ID).strip(),
                limit=20 if opts.get("test") else 0,
                log=lambda m: self._push("log", m),
                stop=lambda: self._stop_flag,
                analyzer=self._analyzer,
                min_s=float(opts.get("min_s", config.MIN_FILE_S)),
                max_s=float(opts.get("max_s", config.MAX_FILE_S)),
                fmt=opts.get("fmt", "wav"),
                sort_ucs=flt.get("sort_ucs", False),
                split=flt.get("split", False),
                keep_words=_words(flt.get("keep", "")),
                drop_words=_words(flt.get("drop", "")),
                unknown=flt.get("unknown"),
                on_event=self._on_event,
                only=only,
                group_cat=opts.get("group", True),
                gap_s=float(opts.get("gap_s", config.GAP_S)),
                bundle=opts.get("bundle", True),
                wild_cont=opts.get("wild", True),
                files=items or None,
                min_level=float(opts.get("min_level", config.MIN_LEVEL_DBFS)),
                vocal=opts.get("vocal"),
                redo=bool(only),  # selected takes are converted again even when already done
                mode=opts.get("mode", "library"),
            )
        except Exception as ex:
            self._push("log", f"ERROR: {ex}")
        self._running = False
        self._push("stopped", {"stopped": self._stop_flag})

    def bundle(self, dst, opts):
        """(Re)build the project sausages from all regions written so far (Options menu)."""
        if self._running:
            return {"ok": False, "msg": "Already running"}
        if not dst or not os.path.isdir(dst):
            return {"ok": False, "msg": "Please choose a destination folder."}
        self._running, self._stop_flag = True, False

        def work():
            """Background thread: load the models if needed, then rebuild."""
            try:
                self._load_models()
                config.GAP_S = max(0.0, float(opts.get("gap_s", config.GAP_S)))
                config.MAX_FILE_S = max(0.0, float(opts.get("max_s", config.MAX_FILE_S)))
                config.OUTPUT_FORMAT = opts.get("fmt", "wav")
                fx_core.feature("library").bundle_project(
                    dst,
                    self._analyzer,
                    (opts.get("creator") or config.CREATOR_ID).strip(),
                    log=lambda m: self._push("log", m),
                    on_event=self._on_event,
                )
            except Exception as ex:
                self._push("log", f"ERROR project sausages: {ex}")
            self._running = False
            self._push("stopped", {"stopped": False, "bundle": True})

        threading.Thread(target=work, daemon=True).start()
        return {"ok": True}

    # ------------------------------------------------------------------
    # Preview playback
    # ------------------------------------------------------------------

    def audio_devices(self):
        """Output devices for the Options menu, and the one chosen."""
        try:
            return {"ok": True, "devices": player.list_devices(), "current": self._player.device_name}
        except Exception as ex:
            return {"ok": False, "msg": str(ex), "devices": [], "current": ""}

    def set_audio_device(self, name):
        """Choose the output device and save it; "" = follow the system default output."""
        self._player.stop()
        self._player.device_name = name or ""
        self._settings["audio_device"] = self._player.device_name
        save_settings(self._settings)
        return True

    def play(self, src, rel, flt, pos=0.0, segments=None, gap_s=0.0):
        """Play a take from pos (seconds); with segments only the kept parts (Result)."""
        self._apply_filter(flt)
        try:
            path = os.path.join(src, rel)
            info = fx_core.read_wav_info(path)
            chans = fx_core.select_channels(fx_core.read_meta(info, path)["tracks"])
            return {
                "ok": True,
                **self._player.play(path, rel, chans, float(pos or 0), segments or None, float(gap_s or 0)),
            }
        except Exception as ex:
            self._player.stop()
            return {"ok": False, "msg": str(ex)}

    def stop_play(self):
        """Stop the preview."""
        return self._player.stop()

    def play_state(self):
        """Playhead position and state, polled by the page while playing."""
        return self._player.state()

    def stop(self):
        """Stop the run after the current take; the next start continues from there."""
        self._stop_flag = True
        return True

    def poll(self, since, view_seq):
        """New events since event number since, the newest track view, and the remaining time."""
        with self._lock:
            evs = [{"seq": s, "kind": k, "data": d} for s, k, d in self._events if s > since]
            v = self._view if self._view_seq > view_seq else None
            vs = self._view_seq
        eta = None
        if self._running and self._n_done and self._t_start:
            per = (time.time() - self._t_start) / max(1, self._n_done)
            eta = per * max(0, self._n_total - self._n_done)
        return {
            "events": evs,
            "seq": self._seq,
            "view": v,
            "view_seq": vs,
            "running": self._running,
            "done": self._n_done,
            "total": self._n_total,
            "eta": eta,
            "device": getattr(self._analyzer, "device", ""),
        }


def main():
    """Open the window (or the Tk fallback when pywebview is not installed)."""
    try:
        import webview
    except Exception:
        import gui

        gui.main()
        return
    api = Api()
    s = api._settings
    win = webview.create_window(
        edition.NAME,
        os.path.join(HERE, "web", "index.html"),
        js_api=api,
        width=s.get("win_w", 1280),
        height=s.get("win_h", 820),
        min_size=(1040, 680),
        background_color="#1C1D1F",  # the dark theme's background, shown until the page has loaded
    )
    api._window = win

    def on_loaded():
        """Page loaded: register the native drop handler (it delivers full file paths)."""
        try:
            from webview.dom import DOMEventHandler

            win.dom.document.events.drop += DOMEventHandler(api._on_drop, True, True)
        except Exception as ex:  # older pywebview: drop shows a hint instead
            print("drag and drop unavailable:", ex)

    win.events.loaded += on_loaded
    webview.start()


if __name__ == "__main__":
    main()
