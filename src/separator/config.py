"""Separator – settings.

Every adjustable value lives here and only here. The app writes the user's choices into this
module before a run (config.MIN_LEVEL_DBFS = …); all other modules read them at call time
(cfg.MIN_LEVEL_DBFS), so a change takes effect without restarting the app.

"(app)" marks values the user sets in the window. All other values are fixed defaults that
only change here in the code.
"""

# ---------------------------------------------------------------------------
# Feature
# ---------------------------------------------------------------------------

# (app) Which tab runs:
#   "library"  FX Library – UCS-named sound effect files
#   "dx"       DX Delete  – the same files and folders, only the dialogue cut
MODE = "library"


# ---------------------------------------------------------------------------
# Cutting
# ---------------------------------------------------------------------------

# Extra time cut before and after every stretch of speech, so breaths and the
# first and last consonants go with the dialogue (seconds).
SPEECH_PAD_S = 0.30

# Pieces left between two lines of dialogue that are shorter than this are dropped
# as well; they are rarely usable as a sound effect (seconds).
MIN_SEGMENT_S = 1.5

# Fade in and out at every cut, so the cuts never click (milliseconds).
FADE_MS = 10

# (app) Parts whose peak stays below this level are cut and never written (dBFS).
MIN_LEVEL_DBFS = -55.0

# (app) Screams, cries, laughs and efforts:
#   "keep"  saved as their own VOICES files (VOXScrm, VOXCry, …)
#   "cut"   removed together with the dialogue
VOCAL_MODE = "keep"

# Classifier labels that are cut exactly like dialogue.
CUT_LABELS = {"SPEECH"}


# ---------------------------------------------------------------------------
# Wild tracks ("Nur-Ton", AT, WT)
# They stay in one piece; only slates and dialogue are cut.
# ---------------------------------------------------------------------------

# (app) Keep wild tracks continuous instead of splitting them into categories.
WILD_CONTINUOUS = True

# A take counts as a wild track when one of these patterns appears in the scene, take, note,
# comments or file name. The iXML flag WILD_TRACK counts as well.
WILD_PATTERNS = [
    r"(?i)\bnur[\s_-]?ton\b",
    r"(?i)\bwild[\s_-]?tracks?\b",
    r"(?i)\bwild\b",
    r"\bWT\d*\b",
    r"\bNT\d*\b",
    r"\bAT\d*\b",
    r"(?i)\batmo[\s_-]?take\b",
]


# ---------------------------------------------------------------------------
# FX Library output
# ---------------------------------------------------------------------------

# (app) One "sausage" file per category and take, instead of one file per sound.
GROUP_BY_CAT = True

# (app) Silence between two sounds inside a sausage file; 0 = back to back (seconds).
GAP_S = 0.5

# (app) Results shorter than this are not written (seconds).
MIN_FILE_S = 3.0

# (app) Longer results are split at sound boundaries; 0 = no limit (seconds).
MAX_FILE_S = 120.0

# (app) Write into CATEGORY/SUBCATEGORY folders instead of the source folder layout.
SORT_BY_CATEGORY = False

# (app) Every used track becomes its own mono file.
SPLIT_TRACKS = False

# CatID and FX name for sounds the classifier is unsure about.
UNCLASSIFIED = ("AMBMisc", "Unclassified")

# CatID, category and subcategory used when nothing else fits.
FALLBACK_CAT = ("AMBMisc", "AMBIENCE", "MISC")

# (app) Build the project sausages (similar sounds from all takes) after every run.
BUNDLE_AFTER_RUN = True
BUNDLE_FOLDER = "Project Sausages"

# Every written region is listed in this file in the destination; it is the input
# for the project sausages.
REGIONS_FILE = ".separator_regions.jsonl"

# UCS file name: CatID_FXName_CreatorID_SourceID_UserNotes.wav
CREATOR_ID = "DMS"  # (app) your ID
SOURCE_ID = "SET"  # replaced by the project name from iXML/bext when there is one


# ---------------------------------------------------------------------------
# Both features
# ---------------------------------------------------------------------------

# (app) "wav" or "wavpack".
OUTPUT_FORMAT = "wav"

# Markers with a length (regions). False writes point markers only.
WRITE_REGIONS = True

# Track filter (app, saved per source folder).
# The words match the start of a track name, case does not matter. "Use" beats "drop",
# so a track called "Boom ISO" is used. Files without track names use every track.
KEEP_TRACKS = ["boom", "bm", "atmo", "atmos", "amb", "ambience", "wild", "wt", "plant", "pm", "plt"]
IGNORE_TRACKS = ["lav", "iso", "mix", "mx", "radio", "rf", "tx", "wl", "funk", "sender"]

# Tracks that match neither list:
#   "fallback"  used only when the file has no other usable track
#   "keep"      always used
#   "drop"      never used
UNKNOWN_TRACKS = "fallback"


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

# Speech detection (Silero VAD). A lower threshold is more sensitive and cuts more.
VAD_THRESHOLD = 0.40

# Shorter speech blips are ignored (a single "ja" is about 200 ms).
VAD_MIN_SPEECH_MS = 200

# Pauses shorter than this inside a sentence do not open a gap in the cut.
VAD_MIN_SILENCE_MS = 250

# Also look for speech on the other mono files of the same take (the lavs), see siblings.py.
USE_SIBLINGS = True

# Cut edges may move up to this far to the quietest point nearby; 0 = off (seconds).
SNAP_S = 0.15

# Analysis window of the sound classifier, and the step between two windows.
# The step is also the resolution of the markers (seconds).
WIN_S = 4.0
HOP_S = 2.0

# Sound classes: AST trained on AudioSet (527 classes).
TAG_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"

# Below this probability the classifier is unsure and the window becomes MISC.
TAG_MIN_PROB = 0.12

# Room, outside and hum classes count only this much against real events, because
# AudioSet tags them on almost every window.
AMBIENCE_WEIGHT = 0.6

# Human voice against everything else. Screams are loud and have hard onsets, so AudioSet often
# also tags them "Slam", "Door" or "Thump". Voice classes (speech, screams, cries, laughs,
# efforts) count this much more than sound classes. Speech and vocal sounds are weighted alike,
# so this never turns a shouted line of dialogue into a scream.
VOICE_WEIGHT = 1.5

# When AST hears a human voice at least this strongly (its "Human voice" class or any speech or
# vocal class), impact-like classes (doors, knocks, hits, thuds) count only IMPACT_WITH_VOICE.
VOICE_GATE = 0.40
IMPACT_WITH_VOICE = 0.6

# Second opinion: a window AST calls a door, knock, hit or thud becomes a voice when CLAP gives
# the voice descriptions together at least this probability. 1.0 = off.
CLAP_VOICE_VETO = 0.55

# (app) Write one CSV per take with the five most likely classes of every window.
DIAGNOSTICS = False

# Set by the engine before a run: <destination>/_diagnostics
DIAG_DIR = ""

# Sound fingerprints for similarity and fine sub-categories (CLAP).
CLAP_MODEL = "laion/larger_clap_general"

# CLAP fallback: below this confidence the window becomes MISC.
MIN_PROB = 0.30

# Quieter windows are room tone without asking the models (dBFS).
SILENCE_DBFS = -60.0
SILENCE_CAT = "AMBRoom"

# Marker label for unsure parts. It never appears in a file name.
UNKNOWN_CAT = "MISC"
