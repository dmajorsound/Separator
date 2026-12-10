"""Separator – finding source files and remembering finished ones.

This module takes care of everything around the source files themselves:

  * the folder scan (find_files) and the expansion of dropped files and folders (expand_paths),
  * the "done" list in the destination, which lets a stopped run continue where it left off,
  * the track-name scan that fills the track filter panel (scan_tracks).
"""

import os

import config as cfg
from metadata import read_meta
from wavio import read_wav_info

# Name of the "done" list in the destination folder, one per feature, so that the FX Library and
# DX Delete can run into the same destination without mixing up what they have finished.
DONE_NAME = {"library": ".separator_done.txt", "dx": ".separator_dx_done.txt"}

# The FX Library's done list was called this in early versions; it is still read.
OLD_DONE_NAME = ".fx_fertig.txt"


# ---------------------------------------------------------------------------
# Which files count as source audio
# ---------------------------------------------------------------------------


def is_audio(name):
    """True for WAV/BWF files.

    macOS resource files ("._Take1.wav") and unfinished downloads or copies (".part") are skipped.
    """
    return (
        name.lower().endswith((".wav", ".bwf")) and not name.startswith("._") and not name.endswith(".part")
    )


def find_files(src, dst):
    """All WAV/BWF files below the source folder, sorted.

    The destination folder is skipped when it lies inside the source folder, so a run never reads
    its own results back in.
    """
    files = []
    dst = os.path.abspath(dst)

    for root, _, names in os.walk(src):
        if os.path.abspath(root).startswith(dst):
            continue
        for n in sorted(names):
            if is_audio(n):
                files.append(os.path.join(root, n))

    return sorted(files)


def expand_paths(paths, dst=None):
    """Dropped files and folders -> sorted list of WAV/BWF files.

    Folders are searched recursively. Hidden folders and the destination folder are skipped.
    """
    out = set()
    dst = os.path.abspath(dst) if dst else None

    for p in paths:
        p = os.path.abspath(p)

        if os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                if dst and os.path.abspath(root).startswith(dst):
                    dirs[:] = []  # do not descend into the destination
                    continue
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                out.update(os.path.join(root, n) for n in names if is_audio(n))

        elif os.path.isfile(p) and is_audio(os.path.basename(p)):
            out.add(p)

    return sorted(out)


def common_root(files):
    """The folder above all given files (for a single file: its own folder).

    Dropped files keep their folder layout relative to this folder in the destination.
    """
    if not files:
        return ""
    return os.path.commonpath([os.path.dirname(f) for f in files])


# ---------------------------------------------------------------------------
# The "done" list
# One line per finished take: relative path <TAB> status <TAB> number of files written.
# ---------------------------------------------------------------------------


def _read_done_file(path):
    """Read one done list -> {relative path: (status, number of files)}.

    Lines from older versions without status or count are read as ("ok", 0).
    """
    out = {}
    if not os.path.exists(path):
        return out

    with open(path, encoding="utf-8") as f:
        for line in f.read().splitlines():
            fields = line.split("\t")
            if not fields[0]:
                continue
            status = fields[1] if len(fields) > 1 else "ok"
            count = int(fields[2]) if len(fields) > 2 and fields[2].isdigit() else 0
            out[fields[0]] = (status, count)

    return out


def read_done(dst):
    """The done list of the current feature (config.MODE) in the destination folder.

    Returns {relative path: (status, number of files)}. For the FX Library, the list of earlier
    versions is read when the current one does not exist yet.
    """
    path = os.path.join(dst, DONE_NAME[cfg.MODE])

    if cfg.MODE != "dx" and not os.path.exists(path):
        path = os.path.join(dst, OLD_DONE_NAME)

    return _read_done_file(path)


# ---------------------------------------------------------------------------
# Track names for the track filter panel
# ---------------------------------------------------------------------------


def scan_tracks(src, limit=0, files=None):
    """Which track names occur in the source files, and how often.

    Only the file headers are read, so this is fast even for thousands of takes.
    limit = 0 scans all files. Returns (number of files, [(track name, count), …]) with the most
    frequent names first.
    """
    counts = {}
    files = files if files is not None else find_files(src, os.path.join(src, "\0"))

    for p in files[: limit or None]:
        try:
            info = read_wav_info(p)
            names = read_meta(info, p)["tracks"]
        except Exception:
            continue  # unreadable file: it shows up as an error in the take list instead

        if not any(names):
            names = ["(no names)"]
        for n in names:
            n = (n or "(empty)").strip()
            counts[n] = counts.get(n, 0) + 1

    return len(files), sorted(counts.items(), key=lambda kv: -kv[1])
