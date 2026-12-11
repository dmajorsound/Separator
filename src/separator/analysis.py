"""Separator – AI analysis.

The Analyzer loads three models:

  * Silero VAD                finds speech
  * AST (AudioSet classifier) names the sound in each window ("Door", "Walk, footsteps", …)
  * CLAP                      turns each window into a sound fingerprint (embedding), used to find
                              similar sounds across takes and as a fallback classifier

analyse() turns one take into "runs": stretches of usable sound between the dialogue, each with
its labelled events. The feature modules (fx_library, dx_delete) decide what to write from them.

How a take is analysed, step by step:

  1. Speech is found on every track of the file and of its sibling files (the lavs).
  2. The speech plus a little padding is cut; the cut edges move to quiet points nearby.
  3. What remains is split into overlapping windows (WIN_S long, every HOP_S), and every window
     is classified (window centered on its piece). Voices beat doors and hits: see pick_category()
     and clap_veto().
  4. Inside the speech, windows are classified too: screams, cries and laughs are rescued and
     kept as their own category.
  5. Single-window flicker is smoothed out, then neighbouring windows are joined into runs.
"""

import os

import numpy as np

import config as cfg
from ucs import AMBIENCE_CATS, AUDIOSET_MAP, HUMAN_VOICE_CLASS, IMPACT_CATS, LABELS, VOCAL_CATS, VOICE_CATS
from wavio import mono, mono_full

# Windows are classified in batches of this size (a good balance of speed and memory).
BATCH = 16


class Analyzer:
    """The three models, loaded once per run (loading takes a few seconds).

    After classify(), two lists describe the classified windows in more detail:
      last_emb  the CLAP fingerprint of every window (None for quiet windows)
      last_top  the five most likely classes of every window, for the diagnostics CSV
    """

    def __init__(self, log=print):
        import torch

        self.torch = torch
        self.log = log
        torch.set_num_threads(os.cpu_count() or 4)

        # --- Speech detection ---
        log("Loading speech detection (Silero VAD) …")
        from silero_vad import get_speech_timestamps, load_silero_vad

        self.vad_model = load_silero_vad()
        self._gst = get_speech_timestamps

        # --- CLAP: fingerprints and fallback classifier ---
        log(f"Loading sound recognition ({cfg.CLAP_MODEL}) …")
        from transformers import ClapModel, ClapProcessor

        self.model = ClapModel.from_pretrained(cfg.CLAP_MODEL).eval()
        self.proc = ClapProcessor.from_pretrained(cfg.CLAP_MODEL)

        # One text prompt per row of LABELS; several prompts may describe the same category.
        self.names = sorted({c for c, *_ in LABELS})
        self.prompt_idx = [self.names.index(c) for c, *_ in LABELS]
        tok = self.proc.tokenizer([p for *_, p in LABELS], padding=True, return_tensors="pt")
        with torch.no_grad():
            t = self._emb(self.model.get_text_features(**tok))
        self.text = torch.nn.functional.normalize(t, dim=-1)

        scale = getattr(self.model, "logit_scale_a", None)
        self.scale = float(scale.exp()) if scale is not None else 100.0

        # Apple Silicon GPU when available.
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model.to(self.device)
        self.text = self.text.to(self.device)

        # --- AST: AudioSet sound classes (the main classifier) ---
        self.tagger = None
        try:
            log(f"Loading sound classes ({cfg.TAG_MODEL}) …")
            from transformers import ASTFeatureExtractor, ASTForAudioClassification

            self.tag_fe = ASTFeatureExtractor.from_pretrained(cfg.TAG_MODEL)
            self.tagger = ASTForAudioClassification.from_pretrained(cfg.TAG_MODEL).eval().to(self.device)

            names = {i: n.strip().lower() for i, n in self.tagger.config.id2label.items()}
            self.tag_names = dict(self.tagger.config.id2label)

            # tag_map: (UCS CatID, AudioSet class index) for every AudioSet class we use.
            self.tag_map, found = [], set()
            for cat, classes in AUDIOSET_MAP.items():
                for cl in classes:
                    ids = [i for i, n in names.items() if n == cl]
                    if ids:
                        self.tag_map.append((cat, ids[0]))
                        found.add(cl)

            # "Human voice" is not mapped to a category; it only tells pick_category that a voice is there.
            ids = [i for i, n in names.items() if n == HUMAN_VOICE_CLASS]
            self.voice_idx = ids[0] if ids else None

            missing = [cl for cls in AUDIOSET_MAP.values() for cl in cls if cl not in found]
            if missing:
                log(f"  ({len(missing)} sound classes not in the model: {', '.join(missing[:6])} …)")

        except Exception as ex:
            log(f"  (sound classes unavailable, using CLAP only: {ex})")
            self.tagger = None

        log(f"Ready (running on {'Apple GPU' if self.device == 'mps' else 'CPU'}).")

    # ------------------------------------------------------------------
    # Speech
    # ------------------------------------------------------------------

    def vad(self, mono16):
        """Speech stretches [(start_s, end_s)] in a 16 kHz mono signal (Silero VAD)."""
        x = level_for_vad(mono16)
        if x is None:
            return []

        ts = self._gst(
            self.torch.from_numpy(x),
            self.vad_model,
            sampling_rate=16000,
            threshold=cfg.VAD_THRESHOLD,
            min_speech_duration_ms=cfg.VAD_MIN_SPEECH_MS,
            min_silence_duration_ms=cfg.VAD_MIN_SILENCE_MS,
            speech_pad_ms=30,
        )
        return [(t["start"] / 16000, t["end"] / 16000) for t in ts]

    # ------------------------------------------------------------------
    # Sound classes
    # ------------------------------------------------------------------

    def classify(self, windows):
        """One label per 48 kHz mono window: a list of (category, probability).

        Windows below MIN_LEVEL_DBFS become "QUIET" (cut, never written); windows below
        SILENCE_DBFS become room tone without asking the models. All others go to AST, or to CLAP
        when AST is not available.
        """
        torch = self.torch
        out = [None] * len(windows)
        top = [None] * len(windows)
        self.last_emb = [None] * len(windows)
        self.last_top = []

        # 1. Level checks; the rest is normalized and queued for the models.
        todo = []
        for i, w in enumerate(windows):
            peak = float(np.max(np.abs(w))) if w.size else 0.0
            if peak <= 10 ** (cfg.MIN_LEVEL_DBFS / 20):
                out[i] = ("QUIET", 1.0)  # below the level threshold: cut, never written
            elif peak <= 10 ** (cfg.SILENCE_DBFS / 20):
                out[i] = (cfg.SILENCE_CAT, 1.0)
            else:
                todo.append((i, w / peak * 0.7))

        # 2. The models, batch by batch.
        for b in range(0, len(todo), BATCH):
            batch = todo[b : b + BATCH]
            feats = self.proc.feature_extractor(
                [w for _, w in batch], sampling_rate=48000, return_tensors="pt"
            )

            # CLAP fingerprints (always: they are needed for the project sausages).
            try:
                a = self._audio(feats)
            except Exception:
                if self.device == "cpu":
                    raise
                # Some Macs fail on the GPU for certain operations; the CPU always works.
                self.log("  (GPU not compatible, continuing on CPU)")
                self.device = "cpu"
                self.model.to("cpu")
                self.text = self.text.cpu()
                a = self._audio(feats)

            for (i, _), row in zip(batch, a.detach().cpu().numpy()):
                self.last_emb[i] = row.astype(np.float32)

            # CLAP scores per category: the best of its prompts.
            logits = self.scale * a @ self.text.T
            per = torch.full((len(batch), len(self.names)), -1e9, device=logits.device)
            for p, n in enumerate(self.prompt_idx):
                per[:, n] = torch.maximum(per[:, n], logits[:, p])

            # AST decides when it is available.
            if self.tagger is not None:
                try:
                    tags = self._tag([w for _, w in batch])
                except Exception as ex:
                    self.log(f"  (sound classes failed, using CLAP: {ex})")
                    self.tagger, tags = None, None
                if tags is not None:
                    # CLAP as a second opinion: is this "door" really a voice?
                    clap = per.softmax(dim=-1).cpu().numpy()
                    voice_cols = [k for k, n in enumerate(self.names) if n in VOICE_CATS]
                    for (i, _), t, tp, pr in zip(batch, tags, self.last_top, clap):
                        clap_voice = {self.names[k]: float(pr[k]) for k in voice_cols}
                        out[i], top[i] = clap_veto(t, clap_voice), tp
                    continue

            # Fallback: CLAP decides.
            prob = per.softmax(dim=-1).cpu().numpy()
            for (i, _), pr in zip(batch, prob):
                k = int(pr.argmax())
                out[i] = (self.names[k] if pr[k] >= cfg.MIN_PROB else cfg.UNKNOWN_CAT, float(pr[k]))
                top[i] = [("CLAP " + self.names[int(j)], float(pr[j])) for j in np.argsort(pr)[::-1][:5]]

        self.last_top = top
        return out

    def _tag(self, waves48):
        """AST on a batch of 48 kHz windows -> one (CatID, probability) per window.

        AudioSet allows several classes at once (sigmoid). For every UCS category the best of its
        AudioSet classes counts; speech and vocal classes compete with the sound classes, so a
        scream inside the dialogue is recognized as a scream. Also fills self.last_top.
        """
        from scipy.signal import resample_poly

        torch = self.torch
        x16 = [resample_poly(w, 1, 3).astype(np.float32) for w in waves48]  # AST expects 16 kHz
        feats = self.tag_fe(x16, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            logits = self.tagger(feats["input_values"].to(self.device)).logits
        prob = torch.sigmoid(logits).cpu().numpy()

        out, self.last_top = [], []
        vi = getattr(self, "voice_idx", None)
        for pr in prob:
            best = {}
            for cat, i in self.tag_map:
                if pr[i] > best.get(cat, 0.0):
                    best[cat] = float(pr[i])
            human_voice = float(pr[vi]) if vi is not None else 0.0
            out.append(pick_category(best, human_voice))

            top5 = np.argsort(pr)[::-1][:5]
            self.last_top.append([(self.tag_names[int(i)], float(pr[i])) for i in top5])

        return out

    # ------------------------------------------------------------------
    # CLAP helpers
    # ------------------------------------------------------------------

    def text_embed(self, prompts):
        """Normalized CLAP text embeddings (numpy) for the fine sub-categories."""
        torch = self.torch
        tok = self.proc.tokenizer(list(prompts), padding=True, return_tensors="pt")
        with torch.no_grad():
            t = self._emb(self.model.to("cpu").get_text_features(**tok))
        self.model.to(self.device)
        return torch.nn.functional.normalize(t, dim=-1).numpy().astype(np.float32)

    def _audio(self, feats):
        """Normalized CLAP audio embeddings (torch, on the current device)."""
        with self.torch.no_grad():
            kw = {k: v.to(self.device) for k, v in feats.items() if hasattr(v, "to")}
            a = self._emb(self.model.get_audio_features(**kw))
        return self.torch.nn.functional.normalize(a, dim=-1)

    @staticmethod
    def _emb(x):
        """The embedding tensor from a model output.

        Different transformers versions return a plain tensor, a tuple or an object with
        pooler_output; this accepts all three.
        """
        if hasattr(x, "pooler_output") and x.pooler_output is not None:
            return x.pooler_output
        if not hasattr(x, "shape"):
            return x[0]
        return x


# ---------------------------------------------------------------------------
# Choosing a category
# ---------------------------------------------------------------------------


def pick_category(best, human_voice=0.0):
    """The category of one window from AST's results -> (CatID, probability).

    best         CatID -> highest AudioSet probability among its classes
    human_voice  AST's probability for the parent class "Human voice"

    Scores, in this order:
      * context classes (room, hum, outside) count AMBIENCE_WEIGHT: they only win when no real
        event is there
      * voice classes (speech, screams, cries, laughs, efforts) count VOICE_WEIGHT: a scream with a
        hard onset is still a voice, even if AudioSet also hears a "Slam"
      * when a voice is clearly there (VOICE_GATE), doors, knocks, hits and thuds count only
        IMPACT_WITH_VOICE
    Below TAG_MIN_PROB the window is MISC.
    """
    voice = max([human_voice] + [p for c, p in best.items() if c in VOICE_CATS])
    voiced = voice >= cfg.VOICE_GATE

    score = {}
    for c, p in best.items():
        w = 1.0
        if c in AMBIENCE_CATS:
            w = cfg.AMBIENCE_WEIGHT
        elif c in VOICE_CATS:
            w = cfg.VOICE_WEIGHT
        elif c in IMPACT_CATS and voiced:
            w = cfg.IMPACT_WITH_VOICE
        score[c] = p * w

    if not score:
        return cfg.UNKNOWN_CAT, 0.0
    cat = max(score, key=score.get)
    p = best[cat]
    return (cat if p >= cfg.TAG_MIN_PROB else cfg.UNKNOWN_CAT), p


def clap_veto(label, clap_voice):
    """CLAP's second opinion on AST's label.

    label       (CatID, probability) from pick_category
    clap_voice  CLAP probability of every voice category (SPEECH, VOXScrm, …) for this window

    A door, knock, hit or thud becomes the most likely voice category when CLAP gives the voice
    descriptions together at least CLAP_VOICE_VETO. Every other label is left alone.
    """
    cat, p = label
    if cat not in IMPACT_CATS or not clap_voice:
        return label
    total = sum(clap_voice.values())
    if total < cfg.CLAP_VOICE_VETO:
        return label
    voice = max(clap_voice, key=clap_voice.get)
    return voice, total


# ---------------------------------------------------------------------------
# Speech detection helpers
# ---------------------------------------------------------------------------


def level_for_vad(x):
    """Bring a 16 kHz signal to a working level for the speech detector.

    Normalizing to the peak (the old way) let one door slam push quiet dialogue down by 30 dB, and
    Silero then missed it. Here the loud speech-like frames (95th percentile of 30 ms RMS, digital
    silence ignored) are set to -20 dBFS, with at most +30 dB of gain and soft clipping on top.
    Returns None for silent signals.
    """
    frame = 480  # 30 ms at 16 kHz
    if x.size == 0:
        return None
    n = len(x) // frame
    if n == 0:
        return None

    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame).astype(np.float64) ** 2, axis=1))
    rms = rms[rms > 1e-6]  # skip digital silence (muted lavs, gaps)
    if rms.size == 0:
        return None

    ref = float(np.percentile(rms, 95))
    gain = min(10 ** (-20 / 20) / max(ref, 1e-9), 10 ** (30 / 20))
    return np.tanh(x * gain).astype(np.float32)


def speech_regions(info, raw, an, path=None):
    """Union of the speech found on every track of this file and of its sibling files.

    Each track is checked on its own: a mono sum of boom and lavs hides quiet speech under the
    louder track, and the lavs carry the cleanest dialogue even if they are never written out.
    Siblings (separate mono files of the same take, see siblings.py) are shifted by their start
    timecode so they line up with this file.

    Results are cached per file on the analyzer, so a lav that is a sibling of several files is
    only analysed once per run.
    """
    from siblings import find

    cache = an.__dict__.setdefault("_vad_cache", {})

    def of_file(p, inf, rw):
        """Speech on all tracks of one file (cached)."""
        key = (os.path.abspath(p), inf.n_frames) if p else None
        if key and key in cache:
            return cache[key]

        if rw is None:
            rw = np.memmap(
                p, dtype=np.uint8, mode="r", offset=inf.data_off, shape=(inf.n_frames * inf.block,)
            )

        found = []
        for ch in range(inf.channels):
            found += an.vad(mono_full(rw, inf, 16000, [ch]))
        found = merge(found)

        if key:
            cache[key] = found
        return found

    speech = list(of_file(path, info, raw))

    if path and cfg.USE_SIBLINGS:
        t0 = (info.time_ref or 0) / info.sr
        dur = info.n_frames / info.sr

        for sib_path, sib_info, _ in find(path):
            if sib_info.sr <= 0:
                continue
            offset = (sib_info.time_ref or 0) / sib_info.sr - t0  # sibling time -> this file's time
            for s, e in of_file(sib_path, sib_info, None):
                s, e = s + offset, e + offset
                if e > 0 and s < dur:
                    speech.append((max(0.0, s), min(dur, e)))

    return merge(speech)


def envelope(raw, info, chans, step_s=0.01):
    """RMS envelope (10 ms frames) of the selected tracks, for snapping cut points.

    Returns (envelope, frame length in seconds).
    """
    x = mono_full(raw, info, 16000, chans)
    hop = int(16000 * step_s)
    n = len(x) // hop
    if n == 0:
        return np.zeros(0), step_s
    return np.sqrt(np.mean(x[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1)), step_s


def snap_cuts(cut, env, step, dur):
    """Move each cut edge to the quietest point nearby.

    This keeps a cut from chopping a footstep or a door in half. A cut may grow by up to SNAP_S,
    but it never shrinks by more than half of SPEECH_PAD_S, so it still covers the speech.
    """
    if env.size == 0 or cfg.SNAP_S <= 0:
        return cut

    def quietest(a, b):
        """Time of the quietest envelope frame between a and b (seconds), or None."""
        i0, i1 = max(0, int(a / step)), min(len(env), int(b / step) + 1)
        return (i0 + int(np.argmin(env[i0:i1]))) * step if i1 > i0 else None

    out = []
    inner = cfg.SPEECH_PAD_S * 0.5
    for s, e in cut:
        # The very start and end of the file are left alone.
        new_s = quietest(s - cfg.SNAP_S, s + inner) if s > 0 else s
        new_e = quietest(e - inner, e + cfg.SNAP_S) if e < dur else e
        out.append((max(0.0, s if new_s is None else new_s), min(dur, e if new_e is None else new_e)))
    return merge(out)


# ---------------------------------------------------------------------------
# Label clean-up and diagnostics
# ---------------------------------------------------------------------------


def smooth(pieces):
    """Remove single-window flicker inside a continuous stretch: DOOR, FIGHT, DOOR -> DOOR.

    Only a window that is less certain than its neighbours is changed. Speech, vocal and level
    decisions (QUIET) are never changed.
    """
    fixed = {"SPEECH", "QUIET", *VOCAL_CATS}
    out = list(pieces)

    for i in range(1, len(out) - 1):
        _, end0, label0, p0 = out[i - 1]
        start1, end1, label1, p1 = out[i]
        start2, _, label2, p2 = out[i + 1]

        touching = abs(end0 - start1) < 1e-6 and abs(end1 - start2) < 1e-6
        if label0 == label2 != label1 and touching and not ({label0, label1} & fixed) and p1 < max(p0, p2):
            out[i] = (start1, end1, label0, p1)

    return out


def write_diagnostics(path, rows):
    """One CSV per take: what the models heard in every window (for tuning on real material).

    rows: (start, end, "kept" or "speech", chosen label, probability, top-5 list) per window.
    The CSV uses ";" as separator so it opens directly in a German Excel.
    """
    import csv

    folder = cfg.DIAG_DIR
    if not folder or not rows:
        return

    os.makedirs(folder, exist_ok=True)
    name = os.path.splitext(os.path.basename(path or "take"))[0] + ".csv"

    header = ["start_s", "end_s", "where", "label", "prob"]
    for n in range(1, 6):
        header += [f"top{n}", f"p{n}"]

    with open(os.path.join(folder, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(header)
        for s, e, where, label, p, top in rows:
            flat = []
            for n, q in (top or [])[:5]:
                flat += [n, f"{q:.3f}"]
            w.writerow([f"{s:.2f}", f"{e:.2f}", where, label, f"{p:.3f}"] + flat)


# ---------------------------------------------------------------------------
# Interval helpers (lists of (start, end) in seconds)
# ---------------------------------------------------------------------------


def merge(iv):
    """Sort intervals and join the ones that overlap or touch."""
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [tuple(x) for x in out]


def invert(iv, dur):
    """The gaps between sorted intervals, from 0 to dur: what is left after cutting iv."""
    out, t = [], 0.0
    for s, e in iv:
        if s > t:
            out.append((t, s))
        t = max(t, e)
    if t < dur:
        out.append((t, dur))
    return out


def _windows(start, end, dur, keep_inside):
    """Split start..end into pieces of HOP_S, each with the analysis window that classifies it.

    Returns (owned, windows): owned are the pieces the labels belong to; windows are WIN_S long
    stretches around them. A last piece shorter than half a hop joins the one before.
    keep_inside=True keeps every window inside start..end (kept audio); False lets it reach
    past the end of a short stretch (speech, so a short scream gets a full window).
    """
    owned, wins = [], []
    t = start
    while t < end - 1e-6:
        owned_end = t + cfg.HOP_S if keep_inside else min(end, t + cfg.HOP_S)
        if end - owned_end < cfg.HOP_S * 0.5:
            owned_end = end

        if keep_inside:
            # The window is centered on its piece, so a piece is named after what happens in it and
            # not after a door two seconds later. Near the edges it moves back inside start..end.
            mid = (t + owned_end) / 2
            ws = max(start, mid - cfg.WIN_S / 2)
            we = min(end, ws + cfg.WIN_S)
            ws = max(start, we - cfg.WIN_S)
        else:
            ws, we = t, min(dur, max(owned_end, t + cfg.WIN_S))

        owned.append((t, owned_end))
        wins.append((ws, we))
        t = owned_end
    return owned, wins


# ---------------------------------------------------------------------------
# One take
# ---------------------------------------------------------------------------


def analyse(info, raw, an, chans, path=None):
    """One take -> (runs, duration in seconds).

    info, raw  the take (wavio.read_wav_info and its audio bytes)
    an         the Analyzer
    chans      the track indices to analyse (from the track filter)
    path       the file path; enables the sibling lookup (lavs in separate files) and the
               diagnostics CSV

    Each run is a dict: start, end (seconds), pieces (every classified window) and events
    (neighbouring windows with the same label joined, with their average probability).
    Also sets info.piece_embs: the CLAP fingerprint of every piece, for the project sausages.
    """
    dur = info.n_frames / info.sr

    # --- 1. What gets cut: speech plus padding, edges moved to quiet points ---
    speech = speech_regions(info, raw, an, path)
    cut = merge([(max(0, s - cfg.SPEECH_PAD_S), min(dur, e + cfg.SPEECH_PAD_S)) for s, e in speech])
    cut = snap_cuts(cut, *envelope(raw, info, chans), dur)
    keep = [k for k in invert(cut, dur) if k[1] - k[0] >= cfg.MIN_SEGMENT_S]

    # --- 2. Classify what is left ---
    owned, wins = [], []
    for s, e in keep:
        o, w = _windows(s, e, dur, keep_inside=True)
        owned += o
        wins += w

    audio = [mono(raw, info, int(ws * info.sr), int(we * info.sr), 48000, chans) for ws, we in wins]
    labels = an.classify(audio) if audio else []
    pieces = [(s, e, label, p) for (s, e), (label, p) in zip(owned, labels)]

    tops = list(getattr(an, "last_top", None) or [None] * len(owned))
    diag = [(s, e, "kept", label, p, t) for (s, e, label, p), t in zip(pieces, tops)]

    embs = getattr(an, "last_emb", None) or [None] * len(owned)
    info.piece_embs = [(s, e, em) for (s, e), em in zip(owned, embs)]

    # --- 3. Rescue screams, cries and laughs from inside the speech ---
    # The speech detector also fires on them. Check what it marked: vocal sounds are kept as their
    # own category (VOICES), real dialogue stays cut.
    if cfg.VOCAL_MODE == "keep" and speech:
        v_owned, v_wins = [], []
        for s, e in speech:
            o, w = _windows(s, e, dur, keep_inside=False)
            v_owned += o
            v_wins += w

        v_audio = [mono(raw, info, int(ws * info.sr), int(we * info.sr), 48000, chans) for ws, we in v_wins]
        v_labels = an.classify(v_audio) if v_audio else []
        v_embs = getattr(an, "last_emb", None) or [None] * len(v_owned)
        v_tops = list(getattr(an, "last_top", None) or [None] * len(v_owned))
        diag += [(s, e, "speech", label, p, t) for (s, e), (label, p), t in zip(v_owned, v_labels, v_tops)]

        for (s, e), (label, p), em in zip(v_owned, v_labels, v_embs):
            if label in VOCAL_CATS:
                pieces.append((s, e, label, p))
                info.piece_embs.append((s, e, em))
        pieces.sort(key=lambda x: x[0])

    # --- 4. Clean up the labels, write the diagnostics ---
    pieces = smooth(pieces)
    if cfg.DIAGNOSTICS:
        write_diagnostics(path, sorted(diag, key=lambda d: d[0]))

    # --- 5. Join neighbouring pieces into runs ---
    # Cut: dialogue labels, quiet parts (FX Library only) and, if wanted, vocal sounds.
    cut_labels = set(cfg.CUT_LABELS)
    if cfg.MODE != "dx":
        cut_labels.add("QUIET")
    if cfg.VOCAL_MODE == "cut":
        cut_labels |= VOCAL_CATS

    runs = []
    for s, e, label, p in pieces:
        if label in cut_labels:
            continue
        if runs and abs(runs[-1]["end"] - s) < 1e-6:
            runs[-1]["end"] = e
            runs[-1]["pieces"].append((s, e, label, p))
        else:
            runs.append({"start": s, "end": e, "pieces": [(s, e, label, p)]})

    # Too short runs are dropped – except vocal ones: a short scream is still a scream.
    runs = [
        r
        for r in runs
        if r["end"] - r["start"] >= cfg.MIN_SEGMENT_S or all(lb in VOCAL_CATS for _, _, lb, _ in r["pieces"])
    ]

    # Events: neighbouring pieces with the same label, joined.
    for r in runs:
        ev = []
        for s, e, label, p in r["pieces"]:
            if ev and ev[-1][2] == label:
                ev[-1][1] = e
                ev[-1][3].append(p)
            else:
                ev.append([s, e, label, [p]])
        r["events"] = [(s, e, label, sum(ps) / len(ps)) for s, e, label, ps in ev]

    return runs, dur
