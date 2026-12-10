"""Separator – app entry point.

Separator                         opens the window (app.py)
Separator --selftest              build check: every package is bundled and the engine runs
Separator --update-test URL DIR   build check: downloads a released installer with the update code
"""

import os
import sys

# Let PyTorch fall back to the CPU for the few operations the Apple GPU (MPS) does not support.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# The modules sit next to this file; make them importable however the app is started.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def selftest():
    """Run by the GitHub build inside the finished app.

    Checks that every package is bundled, then runs every feature of this edition on a small
    synthetic take (12 s of noise, tracks "Boom" and "Lav1") with the real speech detector and a
    stand-in classifier. Fails (exception) when no file is written.
    """
    import struct
    import tempfile
    import numpy as np
    import fx_core
    import torch  # noqa: F401
    import transformers  # noqa: F401
    import webview  # noqa: F401
    import sounddevice as sd

    print("SELFTEST PortAudio:", sd.get_portaudio_version()[1])
    from silero_vad import load_silero_vad, get_speech_timestamps

    vad = load_silero_vad()

    # A 24-bit stereo test take with iXML track names.
    tmp = tempfile.mkdtemp()
    src, dst = os.path.join(tmp, "src"), os.path.join(tmp, "dst")
    os.makedirs(src)
    sr, n = 48000, 48000 * 12
    rng = np.random.default_rng(1)
    x = np.stack([rng.normal(0, 0.05, n), rng.normal(0, 0.05, n)], 1)
    fmt = struct.pack("<HHIIHH", 1, 2, sr, sr * 6, 6, 24)
    ixml = (
        b"<BWFXML><PROJECT>Test</PROJECT><SCENE>1</SCENE><TAKE>1</TAKE><TRACK_LIST>"
        b"<TRACK><INTERLEAVE_INDEX>1</INTERLEAVE_INDEX><NAME>Boom</NAME></TRACK>"
        b"<TRACK><INTERLEAVE_INDEX>2</INTERLEAVE_INDEX><NAME>Lav1</NAME></TRACK></TRACK_LIST></BWFXML>"
    )
    body = (
        fx_core._chunk(b"fmt ", fmt)
        + fx_core._chunk(b"iXML", ixml)
        + fx_core._chunk(b"data", fx_core.encode(x, 3, False).tobytes())
    )
    open(os.path.join(src, "T001.WAV"), "wb").write(
        b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + body
    )

    class Stub:
        """Real speech detection, fixed classification (the large models are not loaded here)."""

        device = "cpu"

        def vad(self, m):
            """Speech with the real Silero model."""
            ts = get_speech_timestamps(torch.from_numpy(m), vad, sampling_rate=16000)
            return [(t["start"] / 16000, t["end"] / 16000) for t in ts]

        def classify(self, w):
            """Every window is room tone, so something is always written."""
            self.last_emb = [None] * len(w)
            return [("AMBRoom", 0.9) for _ in w]

    import edition

    for mode in edition.FEATURES:  # every feature this app was built with
        fx_core.run(src, os.path.join(dst, mode), analyzer=Stub(), log=print, bundle=False, mode=mode)
    print("SELFTEST edition:", edition.NAME, edition.FEATURES)
    out = [f for _, _, fs in os.walk(dst) for f in fs if f.endswith(".wav")]
    print("SELFTEST files:", out, "wavpack:", fx_core.wavpack_bin())
    assert out, "no output written"
    print("SELFTEST OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    elif "--update-test" in sys.argv:
        # GitHub build: Separator --update-test <installer URL of a released version> <folder>
        import updater

        i = sys.argv.index("--update-test")
        sys.exit(updater.self_test(sys.argv[i + 1], sys.argv[i + 2]))
    else:
        import app

        app.main()
