"""P0.4 regression tests for collision-safe, crash-safe artifact writing.

WHY. Two real losses motivated `tomato_fl/run_io.py`:

* R78 destroyed R76's artifact -- both wrote `00_eda/discovery_llm_gpt-oss-120b.json`, because the
  tag was built from model+data_mode only while the runs actually differed in the physics prompt.
  R76's headline is no longer reproducible from any artifact.
* R74 and R84 each ran 3 seeds into ONE filename, so only the last survived -- which is precisely
  how R84's seed-0 "win" (0.880 > 0.862) came to look robust before multiseeding dissolved it.

Plus: no discovery script wrote atomically, so a killed re-run truncated the PREVIOUS artifact.
"""
import json
import os

import pytest

from tomato_fl import run_io as RIO


# ============================================================== tag distinguishes runs
def test_seed_is_in_the_tag():
    """The R74/R84 loss: three seeds must not map to one filename."""
    tags = {RIO.run_tag(model="gpt-oss-120b", seed=s) for s in range(3)}
    assert len(tags) == 3


def test_variant_distinguishes_runs_that_differ_only_in_prompt():
    """The R76/R78 loss: same model, same data_mode, different prompt -> different file."""
    a = RIO.run_tag(model="gpt-oss-120b", seed=0, variant="generic")
    b = RIO.run_tag(model="gpt-oss-120b", seed=0, variant="bst")
    assert a != b


def test_data_mode_and_model_still_distinguish():
    assert RIO.run_tag(model="m", data_mode="curves") != RIO.run_tag(model="m", data_mode="profile")
    assert RIO.run_tag(model="a") != RIO.run_tag(model="b")


def test_model_token_is_filename_safe():
    assert RIO.safe_model_token("meta/llama-3.3:70b") == "meta_llama-3.3_70b"
    assert "/" not in RIO.run_tag(model="meta/llama-3.3:70b")
    assert ":" not in RIO.run_tag(model="meta/llama-3.3:70b")


def test_empty_tag_is_allowed():
    assert RIO.run_tag() == ""


# ============================================================== path resolution
def test_resolve_out_uses_tag(tmp_path):
    p = RIO.resolve_out("discovery_llm", "gpt-oss-120b_s2", eda_dir=str(tmp_path))
    assert os.path.basename(p) == "discovery_llm_gpt-oss-120b_s2.json"


def test_resolve_out_without_tag(tmp_path):
    p = RIO.resolve_out("survival_rate", "", eda_dir=str(tmp_path))
    assert os.path.basename(p) == "survival_rate.json"


def test_out_override_wins(tmp_path):
    target = str(tmp_path / "elsewhere.json")
    assert RIO.resolve_out("x", "y", out_override=target) == os.path.abspath(target)


# ============================================================== atomicity
def test_atomic_write_roundtrips(tmp_path):
    p = tmp_path / "a.json"
    RIO.atomic_write(str(p), {"k": [1, 2, 3]})
    assert json.loads(p.read_text()) == {"k": [1, 2, 3]}


def test_atomic_write_creates_missing_dirs(tmp_path):
    p = tmp_path / "deep" / "nested" / "a.json"
    RIO.atomic_write(str(p), {"ok": True})
    assert p.exists()


def test_failed_write_leaves_the_previous_artifact_intact(tmp_path):
    """The crash case: a run that dies mid-serialization must not truncate the prior result."""
    p = tmp_path / "a.json"
    RIO.atomic_write(str(p), {"good": 1})

    class Unserializable:
        pass

    with pytest.raises(TypeError):
        RIO.atomic_write(str(p), {"bad": Unserializable()})
    assert json.loads(p.read_text()) == {"good": 1}, "previous artifact was damaged"


def test_failed_write_leaves_no_temp_files(tmp_path):
    class Unserializable:
        pass

    with pytest.raises(TypeError):
        RIO.atomic_write(str(tmp_path / "a.json"), {"bad": Unserializable()})
    assert [f for f in os.listdir(tmp_path) if f.endswith(".tmp")] == []


# ============================================================== explicit overwrite guard
def test_guard_blocks_overwrite_then_allows_with_force(tmp_path):
    p = tmp_path / "published.json"
    RIO.atomic_write(str(p), {"published": True})
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        RIO.guard_overwrite(str(p))
    assert RIO.guard_overwrite(str(p), force=True) == str(p)


def test_guard_is_a_noop_for_a_free_path(tmp_path):
    p = str(tmp_path / "new.json")
    assert RIO.guard_overwrite(p) == p
