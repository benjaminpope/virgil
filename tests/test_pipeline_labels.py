"""Small pipeline text and warning-category contracts (no h5py needed)."""

from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "method, label", [("ruffio", "Ruffio method"), ("absil", "Absil method")]
)
def test_quicklook_names_the_limit_method_that_ran(method, label):
    from virgil.pipeline import _quicklook

    run = {
        "stages": {s: {"status": "complete"} for s in ("search", "limits")},
        "config": {},
    }
    summary = {
        "search": {
            "delta_chi2": 30.0,
            "local_nsigma": 5.0,
            "global_nsigma": 4.0,
            "global_nsigma_is_lower_bound": False,
            "n_null": 10,
            "max_sep_mas": 100.0,
        },
        "limits": {"sigma": 5.0, "method": method},
    }
    cells = _quicklook._binary_cells(run, summary, Path("/nonexistent"))
    text = "".join(c[0] for c in cells)
    assert f"({label})" in text
    other = "Absil" if method == "ruffio" else "Ruffio"
    assert other not in text


@pytest.mark.parametrize(
    "name, cls",
    [
        ("DeprecationWarning", DeprecationWarning),
        ("RuntimeWarning", RuntimeWarning),
        ("UserWarning", UserWarning),
        ("NoSuchWarning", UserWarning),
        (
            "ValueError",
            UserWarning,
        ),  # not a Warning: never raised or looked up
    ],
)
def test_saved_member_warning_category_is_restored(name, cls):
    from virgil.pipeline.image import _category

    assert _category(name) is cls


def test_saved_member_warning_uses_the_nearest_builtin_ancestor():
    from virgil._deprecate import CheckWarning
    from virgil.pipeline.image import _builtin_name

    class Mine(CheckWarning):
        pass

    assert _builtin_name(DeprecationWarning) == "DeprecationWarning"
    assert _builtin_name(CheckWarning) == "RuntimeWarning"
    assert _builtin_name(Mine) == "RuntimeWarning"


def test_quicklook_copes_with_a_summary_without_the_limit_method():
    from virgil.pipeline import _quicklook

    run = {
        "stages": {s: {"status": "complete"} for s in ("search", "limits")},
        "config": {},
    }
    summary = {
        "search": {
            "delta_chi2": 30.0,
            "local_nsigma": 5.0,
            "global_nsigma": 4.0,
            "global_nsigma_is_lower_bound": False,
            "n_null": 10,
            "max_sep_mas": 100.0,
        },
        "limits": {"sigma": 5.0},
    }
    cells = _quicklook._binary_cells(run, summary, Path("/nonexistent"))
    assert "contrast curve, the median limit" in "".join(c[0] for c in cells)


def test_a_replayed_check_warning_keeps_its_builtin_category(tmp_path):
    """The saved record is what run_member writes for a CheckWarning."""
    import json
    import warnings

    from virgil._deprecate import CheckWarning
    from virgil.pipeline.image import _builtin_name, _category

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.warn(CheckWarning("probe", check="convergence"))
    saved = json.loads(
        json.dumps(
            [(_builtin_name(w.category), str(w.message)) for w in caught]
        )
    )
    assert _category(saved[0][0]) is RuntimeWarning
