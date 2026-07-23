"""Evidence-based avoid-list augmentation (improvement #8, docs/12 §7.7).

The augmentation must be strictly MONOTONE: it only ever expands the avoid-list with gate-flagged
inverters that are not already catalogued or present, and never re-lists a surviving index form.
"""

from __future__ import annotations

from tomato_fl.sdaap.bootstrap import augment_avoid_list


def test_appends_only_new_uncatalogued_inverters():
    base = "NDVI, PRI, SR"
    inverters = ["CTR2", "NDRE", "WeirdLitIndex"]        # CTR2/NDRE are catalogued; last is not
    catalogued = ["NDVI", "PRI", "SR", "CTR2", "NDRE", "GI"]
    new, added = augment_avoid_list(base, inverters, catalogued)
    assert added == ["WeirdLitIndex"]
    assert new == "NDVI, PRI, SR, WeirdLitIndex"


def test_is_monotone_never_removes_or_menus():
    base = "NDVI, PRI"
    new, added = augment_avoid_list(base, [], ["NDVI", "PRI"])
    assert new == base and added == []                    # nothing to add -> unchanged
    # a surviving (non-inverting) index is never injected: only names passed as inverters can be added
    new2, added2 = augment_avoid_list(base, ["NDRE"], [])
    assert "NDRE" in new2 and added2 == ["NDRE"]
    assert new2.startswith(base)                          # base preserved verbatim (expand-only)


def test_dedupes_case_insensitively():
    base = "ndvi, pri"
    new, added = augment_avoid_list(base, ["NDVI", "NewOne", "newone"], [])
    assert added == ["NewOne"]                            # NDVI already present; newone deduped
    assert new == "ndvi, pri, NewOne"
