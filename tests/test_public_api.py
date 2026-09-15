"""The package's public surface, guarded so it cannot drift.

A module can grow a function, list it in its own ``__all__``, and never
reach ``evalpower.__all__``. Nothing fails; the function is simply not
importable the way the README says it is. That happened three times while the
control and Inspect modules were being written, so it is pinned here.
"""

from __future__ import annotations

import importlib
from typing import List

import evalpower

# Every module whose public names the package re-exports. A module added here
# without its names reaching evalpower.__all__ fails the first test below.
REEXPORTED_MODULES = [
    "evalpower.control",
    "evalpower.control_report",
    "evalpower.inspect_log",
    "evalpower.metrics",
    "evalpower.planning",
    "evalpower.report",
    "evalpower.verdicts",
]

# Names a submodule exports that the package root deliberately does not, with
# the reason. Anything else missing is an oversight, not a decision.
DELIBERATELY_NOT_REEXPORTED = {
    # Constants that only make sense next to the function they parameterise.
    "DEFAULT_AUDIT_BUDGET",
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_BOOTSTRAP_SEED",
    "DEFAULT_CONFIDENCE",
    "DEFAULT_DISAGREEMENT_TOLERANCE",
    "DEFAULT_POWER",
    "DEFAULT_THRESHOLD",
    "REQUIRED_COLUMNS",
    "UNPRICED_TERMS",
}


def _exported_by(module_name: str) -> List[str]:
    """Return a module's own ``__all__``."""
    module = importlib.import_module(module_name)
    return list(getattr(module, "__all__", []))


def test_every_submodule_export_reaches_the_package_root() -> None:
    root = set(evalpower.__all__)
    missing = {}
    for module_name in REEXPORTED_MODULES:
        absent = [
            name
            for name in _exported_by(module_name)
            if name not in root and name not in DELIBERATELY_NOT_REEXPORTED
        ]
        if absent:
            missing[module_name] = sorted(absent)
    assert missing == {}, "public names that never reached evalpower.__all__: {0}".format(missing)


def test_every_name_in_all_is_actually_importable() -> None:
    # An entry in __all__ that no attribute backs makes `from evalpower import
    # *` raise, which is the one thing __all__ exists to make safe.
    absent = [name for name in evalpower.__all__ if not hasattr(evalpower, name)]
    assert absent == []


def test_all_is_sorted_and_free_of_duplicates() -> None:
    names = list(evalpower.__all__)
    assert names == sorted(names), "__all__ is not sorted"
    assert len(names) == len(set(names)), "__all__ has duplicates"


def test_the_package_ships_a_py_typed_marker() -> None:
    # Without it a consumer's type checker treats every import from this
    # package as Any, so the annotations throughout it do nothing for anyone.
    from pathlib import Path

    marker = Path(evalpower.__file__).resolve().parent / "py.typed"
    assert marker.exists(), "evalpower/py.typed is missing, so the annotations are invisible"
