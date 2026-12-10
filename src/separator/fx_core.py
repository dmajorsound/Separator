"""Separator – public entry point for the app windows and the self-test.

This module holds no code of its own. It re-exports the engine's functions from the modules
below, so that app.py, gui.py, player.py and main.py only ever need to import fx_core.
Settings are NOT here: read and change them in config.

Module layers (each one only uses the ones above it):

    config      all settings in one place
    wavio       WAV/BWF/RF64 reading and writing, markers, WavPack
    ucs         UCS categories, file names, descriptions
    metadata    recorder metadata (bext, iXML, INFO) and the track filter
    files       source files, drag and drop, the "done" list
    siblings    mono files that belong to the same take (boom and lavs as separate files)
    analysis    AI models and the per-take analysis
    views       data for the track view and the take list
    fx_library  feature: UCS-named FX files and project sausages
    dx_delete   feature: same files and folders, only the dialogue cut
    engine      run loop for both features, loads the feature modules on demand
    edition     which features this app contains (full, FX only, DX only)
    updater     update check and installer download from GitHub
"""

import edition
from analysis import Analyzer, analyse
from engine import feature, preview, run  # feature("library") / feature("dx") returns the feature module
from files import common_root, expand_paths, find_files, is_audio, read_done, scan_tracks
from metadata import classify_track, list_info, new_bext, new_ixml, read_meta, select_channels
from ucs import AUDIOSET_MAP, DE_NAMES, LABELS, UCS, VOCAL_CATS, description, ucs_name
from views import file_summary, file_view
from wavio import (
    WavInfo,
    _chunk,
    decode,
    encode,
    frames_bytes,
    marker_chunks,
    mono,
    mono_full,
    peaks,
    read_wav_info,
    tc,
    to_wavpack,
    wavpack_bin,
    write_bwf,
)

# Everything listed here is part of the public surface; the linter must not remove these imports.
__all__ = [
    "edition",
    "Analyzer", "analyse",
    "feature", "preview", "run",
    "common_root", "expand_paths", "find_files", "is_audio", "read_done", "scan_tracks",
    "classify_track", "list_info", "new_bext", "new_ixml", "read_meta", "select_channels",
    "AUDIOSET_MAP", "DE_NAMES", "LABELS", "UCS", "VOCAL_CATS", "description", "ucs_name",
    "file_summary", "file_view",
    "WavInfo", "_chunk", "decode", "encode", "frames_bytes", "marker_chunks", "mono", "mono_full",
    "peaks", "read_wav_info", "tc", "to_wavpack", "wavpack_bin", "write_bwf",
]  # fmt: skip
