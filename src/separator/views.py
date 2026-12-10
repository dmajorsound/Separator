"""Separator – data for the window.

file_view()     the track view of one take: waveform peaks per track, which tracks are used,
                which parts are kept and which sound regions were found
file_summary()  the short header data shown in the take list (reads no audio)

Both return plain dicts and lists, so they go to the web page as JSON unchanged.
"""

import os

from analysis import merge
from metadata import classify_track, read_meta, select_channels
from ucs import DE_NAMES
from wavio import peaks, read_wav_info, tc


def file_view(path, info, meta, raw, parts=None, rel=""):
    """Everything the track view needs for one take.

    parts is what the feature would write (preview_parts); None means "not analysed yet", and the
    view then shows only the waveforms.
    """
    dur = info.n_frames / info.sr
    pk = peaks(raw, info)
    used = set(select_channels(meta["tracks"]))
    # One lane per track. Files without track names use every track ("keep").
    lanes = []
    for i in range(len(pk)):
        name = meta["tracks"][i] or f"Track {i + 1}"
        cls = classify_track(meta["tracks"][i]) if any(meta["tracks"]) else "keep"
        lanes.append({"name": name, "cls": cls, "used": i in used, "peaks": pk[i]})
    v = {
        "rel": rel,
        "file": meta["file"],
        "dur": round(dur, 3),
        "tc": tc(info.time_ref / info.sr),
        "scene": meta.get("scene", ""),
        "take": meta.get("take", ""),
        "note": meta.get("note", ""),
        "wild": meta["wild"],
        "sr": info.sr,
        "bits": info.bits,
        "lanes": lanes,
        "analysed": parts is not None,
        "fx": [],
        "keep": [],
    }
    # Kept parts (everything else is shown as cut) and the labelled sound regions.
    if parts is not None:
        for pt in parts:
            for sg in pt["segs"]:
                v["keep"].append([round(sg["start"], 3), round(sg["end"], 3)])
                for s, e, label, _ in sg["events"]:
                    v["fx"].append([round(s, 3), round(e, 3), label, DE_NAMES.get(label, label)])
        v["keep"] = [list(x) for x in merge([tuple(k) for k in v["keep"]])]
    return v


def file_summary(path, src):
    """Quick header data for the take list (reads no audio)"""
    info = read_wav_info(path)
    meta = read_meta(info, path)
    return {
        "rel": os.path.relpath(path, src),
        "dur": round(info.n_frames / info.sr, 2),
        "sr": info.sr,
        "bits": info.bits,
        "ch": info.channels,
        "scene": meta.get("scene", ""),
        "take": meta.get("take", ""),
        "wild": meta["wild"],
        "tracks": [t or "" for t in meta["tracks"]],
    }
