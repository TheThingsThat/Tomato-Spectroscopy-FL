"""Collision-safe, crash-safe artifact writing for experiment runners (P0.4).

TWO REAL LOSSES motivated this module.

1. **R78 destroyed R76's artifact.** Both wrote `00_eda/discovery_llm_gpt-oss-120b.json`, because
   the output tag was built from `model + data_mode` only. R78 changed the *physics prompt string*
   inside `llm_operator.py`, which is not part of the tag, so the two runs collided silently. The
   file on disk is R78's; R76's headline ("the gate caught 2 live rediscoveries") now survives only
   as prose in `RESULTS_LOG.md` and is no longer reproducible from any artifact.

2. **Seed-0-only runs overwrite each other.** R74 and R84 each ran 3 seeds into one filename, so
   only the last survives. Any multiseed re-run (B5) would repeat the loss.

No discovery script used atomic writes either, so a crashed or killed re-run truncated the
*previous* artifact — losing data without producing any.

`run_tag` puts seed and variant into the filename; `atomic_write` makes a partial write
impossible. Both are deliberately tiny so adopting them is a one-line change per site.
"""
from __future__ import annotations

import json
import os
import tempfile

EDA_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_eda"))


def atomic_write(path, obj, **json_kw):
    """Write JSON via a temp file + `os.replace`, so readers never see a partial artifact.

    `os.replace` is atomic within a filesystem: the destination either has the old complete
    contents or the new complete contents, never a truncated mix.
    """
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2, **json_kw)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def safe_model_token(model):
    """`meta/llama-3.3:70b` -> `meta_llama-3.3_70b` (filename-safe)."""
    return str(model).replace("/", "_").replace(":", "_")


def run_tag(model=None, data_mode=None, seed=None, variant=None):
    """Build the distinguishing part of an artifact filename.

    Include EVERY axis a run varies along. A tag that omits an axis is how R76 was lost: two runs
    differing only in the prompt text mapped to one filename. When you add a new axis to a script,
    add it here too — `variant` exists for exactly that.
    """
    parts = []
    if model:
        parts.append(safe_model_token(model))
    if data_mode:
        parts.append(str(data_mode))
    if variant:
        parts.append(str(variant))
    if seed is not None:
        parts.append("s%d" % int(seed))
    return "_".join(parts)


def resolve_out(basename, tag="", out_override=None, eda_dir=None):
    """Absolute path for `00_eda/<basename>[_<tag>].json`, or `out_override` verbatim."""
    if out_override:
        return os.path.abspath(out_override)
    stem = "%s_%s" % (basename, tag) if tag else basename
    return os.path.join(eda_dir or EDA_DIR, "%s.json" % stem)


def guard_overwrite(path, force=False, reason="this run"):
    """Raise unless `path` is free or `force`.

    Used where an existing artifact is a published result rather than a scratch file. Callers that
    legitimately re-run pass `force=True`; the point is that overwriting is a *decision*, not an
    accident.
    """
    if os.path.exists(path) and not force:
        raise SystemExit(
            "refusing to overwrite an existing artifact:\n  %s\n"
            "%s would replace it. Pass force=True / --force if that is intended, or choose a "
            "different tag (seed/variant) so both runs are kept." % (path, reason))
    return path
