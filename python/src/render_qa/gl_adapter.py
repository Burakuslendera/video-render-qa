"""WebGL adapter check of seek-parity: a render that was meant to run on the GPU must not finish on a software
rasteriser (SwiftShader and friends) or on an adapter that cannot be identified.

The scene under test prints one ``GL_ADAPTER <renderer>`` line per WebGL canvas (Remotion needs ``--log=verbose`` to show
browser console output). ``check`` turns the adapters seen in the logs of every Remotion call into a verdict:

* ``ok``       every adapter is hardware and all calls used the same adapter (or software was asked for explicitly)
* ``software`` a software rasteriser drew frames although the GPU was expected          -> result FAIL
* ``mixed``    two different adapters in one run (e.g. the sequence on the card, a still on SwiftShader) -> FAIL
* ``masked``   the adapter name is empty, masked or generic: it cannot be verified       -> NOTM
* ``missing``  no ``GL_ADAPTER`` line at all (the scene does not print one)               -> NOTM

Only an explicit ``--gl swangle|swiftshader`` or ``disable-gpu`` in the Chromium flags means "software is intended".
``--allow-unverified-gl`` turns the NOTM verdicts (``masked``, ``missing``) into a recorded warning; it never excuses
software or mixed adapters.

The same rules, with the same pattern lists, are implemented in channel-studio ``scripts/gl_guard.mjs``.
"""
from __future__ import annotations

import json
import re

SOFTWARE_GL = ("swangle", "swiftshader")

_SOFTWARE = [re.compile(p, re.I) for p in (
    r"swiftshader", r"subzero", r"llvmpipe", r"softpipe", r"microsoft basic render", r"\bwarp\b", r"software",
    r"mesa offscreen", r"apple software")]
_MASKED_EXACT = {"", "null", "undefined", "webkit webgl", "webgl", "mozilla", "angle", "masked"}
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_LINE = re.compile(r'GL_ADAPTER ([^"\r\n]*)')


def adapters_in(text: str) -> list[str]:
    """Every ``GL_ADAPTER <name>`` of a log text, in order (ANSI colours removed)."""
    return [m.group(1).strip() for m in _LINE.finditer(_ANSI.sub("", text or ""))]


def classify(name: str) -> str:
    n = (name or "").strip()
    if n.lower().startswith("masked:"):
        return "masked"
    if any(p.search(n) for p in _SOFTWARE):
        return "software"
    if n.lower() in _MASKED_EXACT:
        return "masked"
    return "hardware"


def effective_gl(gl: str | None, extra: list[str] | None) -> str:
    """The --gl value that reaches Remotion: a --gl=... in the extra arguments comes last and wins."""
    value = gl or ""
    for a in extra or []:
        if a.startswith("--gl="):
            value = a[5:]
    return value


def software_intended(gl: str | None, chromium_flags: str | None, extra: list[str] | None) -> bool:
    """True only for an explicit software choice: --gl swangle|swiftshader, or disable-gpu in the Chromium flags."""
    if effective_gl(gl, extra).strip().lower() in SOFTWARE_GL:
        return True
    flags = chromium_flags
    for a in extra or []:
        if a.startswith("--chromium-flags="):
            flags = a[len("--chromium-flags="):]
    if flags:
        try:
            obj = json.loads(flags)
        except (TypeError, ValueError):
            return False
        return isinstance(obj, dict) and obj.get("disable-gpu") in (True, "true", 1)
    return False


def check(per_call: dict[str, list[str]], *, software_ok: bool, allow_unverified: bool = False,
          sequence_unknown: bool = False) -> dict:
    """per_call: label -> adapters printed by that Remotion call. Returns the gl_check record.

    ``result`` is None (no influence), ``FAIL`` or ``NOTM``; ``verdict`` is one of the names in the module docstring.
    """
    seen = [a for names in per_call.values() for a in names]
    unique = list(dict.fromkeys(seen))
    rec = {"software_intended": software_ok, "allow_unverified": allow_unverified, "adapters": unique,
           "per_call": {k: list(dict.fromkeys(v)) for k, v in per_call.items()},
           "sequence_adapter_unknown": sequence_unknown, "verdict": "ok", "result": None, "reason": None}

    def bad(verdict: str, result: str, reason: str) -> dict:
        rec.update(verdict=verdict, result=result, reason=reason)
        return rec

    softs = [a for a in unique if classify(a) == "software"]
    if softs and not software_ok:
        return bad("software", "FAIL", f"a software rasteriser drew frames ({softs[0]}) although the GPU was expected; "
                                      "pass --gl swangle only for an intended software render")
    if len(unique) > 1:
        return bad("mixed", "FAIL", "more than one WebGL adapter in one run: " + " | ".join(unique))
    if not unique:
        if allow_unverified:
            rec["reason"] = "no GL_ADAPTER line in the Remotion logs; accepted by --allow-unverified-gl"
            return rec
        return bad("missing", "NOTM", "no GL_ADAPTER line in the Remotion logs: the adapter cannot be verified "
                                      "(the scene must print it, see glProbe in channel-studio; or --allow-unverified-gl)")
    silent = [k for k, names in per_call.items() if not names and not (sequence_unknown and k == "sequence")]
    if silent:
        # one call proved the card, another printed nothing: that call's adapter is unverified, never a PASS
        if allow_unverified:
            rec["reason"] = ("no GL_ADAPTER line from " + ", ".join(silent) + "; accepted by --allow-unverified-gl")
            return rec
        return bad("missing", "NOTM", "no GL_ADAPTER line from " + ", ".join(silent)
                                      + ": that call's adapter cannot be verified")
    if classify(unique[0]) == "masked":
        if allow_unverified:
            rec["reason"] = f"adapter masked or generic ({unique[0] or 'empty'}); accepted by --allow-unverified-gl"
            return rec
        return bad("masked", "NOTM", f"the WebGL adapter is masked or generic ({unique[0] or 'empty'}): it cannot be verified")
    return rec
