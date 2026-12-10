"""Separator – DX Delete (feature module).

Keeps every file where it is, with its exact name and all its tracks, and only cuts the dialogue
and the slates. Markers show what is left and where it came from. Nothing is renamed: no UCS
names, the recorder's own description and iXML USER block stay as they are.

This module uses the shared engine and nothing from the FX Library, so it can be built as its own
app ("Separator DX", see edition.py).
"""

import os

import numpy as np

import config as cfg
from analysis import analyse
from metadata import list_info, new_bext, new_ixml, read_meta, select_channels
from ucs import DE_NAMES
from views import file_view
from wavio import _chunk, read_wav_info, tc, to_wavpack, write_bwf

# Feature interface (see engine.py)
KEY = "dx"
TITLE = "DX Delete"


def preview_parts(runs, meta):
    """Feature interface: what the track view shows as kept.

    DX Delete writes one file per take, so everything that is not dialogue is one part.
    """
    segs = [{"start": r["start"], "end": r["end"], "events": r["events"], "cut": True} for r in runs]
    return [{"cat": "*", "segs": segs}] if segs else []


def process(path, dst, rel_dir, an, dry, log, rel, view=None, **_):
    """Feature interface: process one take.

    Writes the take to the same relative folder under dst with exactly the same file name, all
    tracks kept, only dialogue (and slates) cut, with a marker at every kept sound and "CUT/" at
    every join. Returns (status, outputs, message) for the engine.
    """
    # --- 1. Read and analyse ---
    info = read_wav_info(path)
    meta = read_meta(info, path)
    chans = select_channels(meta["tracks"])  # tracks the dialogue is detected on
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=info.data_off, shape=(info.n_frames * info.block,))
    if not chans:
        chans = list(range(info.channels))  # no usable track name: listen to all of them
    runs, dur = analyse(info, raw, an, chans, path)
    segs = [{"start": r["start"], "end": r["end"], "events": r["events"], "cut": True} for r in runs]
    if view:
        view(file_view(path, info, meta, raw, [{"cat": "*", "segs": segs}] if segs else [], rel))
    if not segs:
        return "dialog", [], "dialogue only"

    # --- 2. Which audio frames are kept, and the markers ---
    sr, all_ch = info.sr, list(range(info.channels))
    frame_runs, markers, out_pos = [], [], 0
    for i, sg in enumerate(segs):
        s_f, e_f = int(round(sg["start"] * sr)), min(info.n_frames, int(round(sg["end"] * sr)))
        if e_f <= s_f:
            continue
        frame_runs.append((s_f, e_f))
        for j, (s, e, label, p) in enumerate(sg["events"]):
            es = int(round(s * sr)) - s_f  # event start inside this kept part (frames)
            src_tc = tc((info.time_ref + int(round(s * sr))) / sr)  # timecode in the original
            prefix = "CUT/ " if (j == 0 and i > 0) else ""  # first marker after a cut shows the join

            # Marker text, e.g. "CUT/ DOORWood | Holztür | 10:23:41.120" (the German term is intended)
            markers.append(
                (
                    out_pos + max(0, es),
                    max(0, int(round((e - s) * sr))),
                    f"{prefix}{label} | {DE_NAMES.get(label, label)} | {src_tc}",
                )
            )
            log.writerow(
                [
                    rel,
                    rel,
                    label,
                    DE_NAMES.get(label, label),
                    f"{p:.2f}",
                    f"{s:.3f}",
                    src_tc,
                    f"{(out_pos + es) / sr:.3f}",
                    f"{e - s:.3f}",
                ]
            )
        out_pos += e_f - s_f
    # --- 3. Write: same folder, same name, all tracks ---
    out_dir = os.path.join(dst, rel_dir)
    out_path = os.path.join(out_dir, os.path.basename(path))  # exactly the original file name
    if not dry:
        new_ref = info.time_ref + frame_runs[0][0]  # the new file starts at the first kept frame
        extra = _chunk(
            b"bext",
            new_bext(
                info.bext,
                new_ref,
                None,
                f"A=PCM,T=Separator DX Delete: dialogue removed, {len(frame_runs)} parts",
            ),
        )
        if info.ixml:
            extra += _chunk(b"iXML", new_ixml(info.ixml, new_ref, all_ch, meta["tracks"], None))
        if info.list_info:
            extra += list_info(info.list_info)
        os.makedirs(out_dir, exist_ok=True)
        write_bwf(out_path, info, all_ch, frame_runs, raw, extra, markers, 0)  # 0 = no gap between parts
        if cfg.OUTPUT_FORMAT == "wavpack":
            out_path = to_wavpack(out_path, {})
    elif cfg.OUTPUT_FORMAT == "wavpack":
        out_path = os.path.splitext(out_path)[0] + ".wv"  # dry run: only the name

    # --- 4. Report for the take list ---
    o = {
        "name": os.path.basename(out_path),
        "dir": rel_dir or ".",
        "catid": "DX",
        "dur": round(out_pos / sr, 1),
        "markers": len(markers),
    }
    return "ok", [o], f"({dur:.0f}s) → {o['name']} ({o['dur']:.0f}s, {len(markers)} markers)"
