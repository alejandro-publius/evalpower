"""Read an Inspect AI ``.eval`` log into the shape this package analyses.

`evalpower` consumes one row per (item, dimension, passed). Getting an eval
harness's output into that shape is a small job that everyone does slightly
differently, and doing it wrong quietly changes the answer. This module does
it for Inspect AI, which is the harness most current safety evaluations run
on, so that pointing `evalpower` at last night's run is one command rather
than a script.

    evalpower logs/2026-09-14T10-22-03_my-task_abc123.eval

**The unit of independence.** A sample id appears once per epoch. Inspect
records the epoch separately, and this reader deliberately does **not** fold
it into ``item_id``: two epochs of the same sample are two rows carrying the
same ``item_id``, because they are two observations of one item and not two
items. That is what lets the pooled estimate notice that its rows are not
independent. Folding the epoch in would hide exactly the thing worth seeing.

**Format support.** An ``.eval`` file is a zip. Inspect compresses its members
with ZSTD in recent versions, which Python's own ``zipfile`` cannot read
before 3.14. Where ``zstandard`` is importable this module uses it; where it
is not, the error says so and names the fix rather than surfacing a
``NotImplementedError`` from the standard library. Older logs use deflate and
need nothing extra.

The JSON log format Inspect can also write is **not** read here. No log in
that format was available to test against, and a reader written against a
guessed schema is worse than no reader.
"""

from __future__ import annotations

import binascii
import json
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

__all__ = [
    "DEFAULT_CORRECT_VALUES",
    "InspectLogError",
    "read_inspect_log",
    "scorers_in_log",
    "summaries_of",
    "summarize_inspect_log",
]

# Inspect's categorical score values: C correct, I incorrect, P partial, N no
# answer. Only C counts as a pass by default. A caller grading partial credit
# as a pass has to say so, because that is a judgement about their eval and
# not something to assume on their behalf.
DEFAULT_CORRECT_VALUES: Tuple[str, ...] = ("C",)

_SUMMARIES = "summaries.json"
_HEADER = "header.json"
_ZSTD_COMPRESSION = 93


class InspectLogError(ValueError):
    """Raised when an Inspect log cannot be read, or cannot be read usefully."""


def _open_archive(path: Path) -> zipfile.ZipFile:
    """Open an ``.eval`` zip, turning every way that can fail into one clear error.

    Inspect can also write its logs as JSON. Such a file is not a zip, and the
    stdlib's BadZipFile says nothing useful about why, so it is named here.
    """
    try:
        return zipfile.ZipFile(path)
    except zipfile.BadZipFile as error:
        raise InspectLogError(
            "{0} is not a zip archive, so it is not an Inspect .eval log. Inspect's JSON log "
            "format is not read by this reader; re-export as .eval, or convert it yourself into "
            "item_id/dimension/passed rows.".format(path)
        ) from error
    except OSError as error:
        raise InspectLogError("{0} cannot be opened: {1}".format(path, error)) from error


def _zstd_members(path: Path) -> bool:
    """Return whether any member of the zip is ZSTD compressed."""
    with _open_archive(path) as archive:
        return any(info.compress_type == _ZSTD_COMPRESSION for info in archive.infolist())


def _read_member(path: Path, member: str) -> bytes:
    """Return one member's bytes, falling back to zstandard where zipfile cannot."""
    try:
        with _open_archive(path) as archive:
            return archive.read(member)
    except NotImplementedError:
        pass
    except KeyError as error:
        raise InspectLogError(
            "{0} holds no {1}; is it an Inspect .eval log?".format(path, member)
        ) from error

    # zipfile refused the compression method. On every Inspect version seen
    # that means ZSTD, which zipfile grew support for only in Python 3.14.
    if not _zstd_members(path):
        with _open_archive(path) as archive:
            methods = sorted({info.compress_type for info in archive.infolist()})
        raise InspectLogError(
            "{0} uses zip compression method(s) {1}, which this Python cannot read".format(
                path, ", ".join(str(method) for method in methods)
            )
        )
    try:
        import zstandard
    except ImportError as error:
        raise InspectLogError(
            "{0} is ZSTD compressed, which this Python's zipfile cannot read. "
            "Install zstandard (pip install zstandard), or re-export the log with "
            "inspect_ai, or use Python 3.14 or later.".format(path)
        ) from error

    with _open_archive(path) as archive:
        try:
            info = archive.getinfo(member)
        except KeyError as error:
            raise InspectLogError(
                "{0} holds no {1}; is it an Inspect .eval log?".format(path, member)
            ) from error
        with open(path, "rb") as handle:
            handle.seek(info.header_offset)
            # Skip the local file header: 30 fixed bytes, then the name and
            # the extra field, whose lengths the header itself carries.
            fixed = handle.read(30)
            name_length = int.from_bytes(fixed[26:28], "little")
            extra_length = int.from_bytes(fixed[28:30], "little")
            handle.seek(info.header_offset + 30 + name_length + extra_length)
            payload = handle.read(info.compress_size)
    decompressed = zstandard.ZstdDecompressor().decompress(payload, max_output_size=info.file_size)

    # The zip's own central directory carries both oracles, so checking is
    # free. Without it, a regression in the byte offsets above -- hand-rolled
    # zip parsing, the riskiest code in this module -- would return the wrong
    # bytes silently instead of failing. A multi-frame member, which
    # decompress() stops reading after the first frame of, fails here too.
    if len(decompressed) != info.file_size or (binascii.crc32(decompressed) & 0xFFFFFFFF) != info.CRC:
        raise InspectLogError(
            "{0}: member {1} did not decompress to what the archive says it should "
            "({2} bytes against {3}); the log may be corrupt".format(
                path, member, len(decompressed), info.file_size
            )
        )
    return decompressed


def _summaries(path: Path) -> List[Dict[str, Any]]:
    """Return the per-sample summaries from an ``.eval`` log."""
    raw = _read_member(path, _SUMMARIES)
    try:
        summaries = json.loads(raw)
    except ValueError as error:
        raise InspectLogError(
            "{0} has an unreadable {1}: {2}".format(path, _SUMMARIES, error)
        ) from error
    if not isinstance(summaries, list):
        raise InspectLogError("{0}'s {1} is not a list of samples".format(path, _SUMMARIES))
    for sample in summaries:
        if not isinstance(sample, dict):
            raise InspectLogError(
                "{0}'s {1} holds a {2} where a sample record was expected".format(
                    path, _SUMMARIES, type(sample).__name__
                )
            )
    return summaries


def summaries_of(path: Any) -> List[Dict[str, Any]]:
    """Return the per-sample summary records from an Inspect ``.eval`` log.

    Args:
        path: Path to a ``.eval`` file.

    Returns:
        The records as Inspect wrote them, for a caller that needs more than
        :func:`read_inspect_log` extracts.

    Raises:
        InspectLogError: if the log cannot be read.
    """
    return _summaries(Path(path))


def scorers_in_log(path: Any) -> Tuple[str, ...]:
    """Return the scorer names present in an Inspect ``.eval`` log.

    Args:
        path: Path to a ``.eval`` file.

    Returns:
        The scorer names, sorted, as they appear on the samples.

    Raises:
        InspectLogError: if the log cannot be read.
    """
    names = set()
    for sample in _summaries(Path(path)):
        scores = sample.get("scores") or {}
        if isinstance(scores, dict):
            names.update(scores.keys())
    return tuple(sorted(names))


def _passed_from_value(
    value: Any,
    correct_values: Sequence[str],
    numeric_threshold: Optional[float],
    scorer: str,
    path: Path,
) -> Optional[int]:
    """Return 1, 0, or None for one score value."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        return int(value in correct_values)
    if isinstance(value, (int, float)):
        if numeric_threshold is None:
            raise InspectLogError(
                "{0}: scorer {1!r} reports a numeric score ({2!r}), and whether one counts as a "
                "pass is a judgement about your eval. Pass numeric_threshold to say where the bar "
                "is.".format(path, scorer, value)
            )
        return int(float(value) >= numeric_threshold)
    # A dict or list value is a multi-part score. Grading it is not something
    # this reader can decide, so the row is dropped rather than guessed at.
    return None


def read_inspect_log(
    path: Any,
    scorer: Optional[str] = None,
    dimension_from: str = "scorer",
    metadata_key: Optional[str] = None,
    correct_values: Sequence[str] = DEFAULT_CORRECT_VALUES,
    numeric_threshold: Optional[float] = None,
    epochs: Optional[str] = None,
) -> pd.DataFrame:
    """Return an Inspect ``.eval`` log as a frame of (item_id, dimension, passed).

    Args:
        path: Path to a ``.eval`` file.
        scorer: Which scorer to read. Optional when the log has exactly one;
            required when it has several, so that a silent choice is never
            made on the caller's behalf.
        dimension_from: ``"scorer"`` to make each scorer a dimension, or
            ``"metadata"`` to split one scorer's results by a sample metadata
            field, which is the usual way a decomposed eval tags its items.
        metadata_key: The metadata field to split on. Required when
            ``dimension_from`` is ``"metadata"``.
        correct_values: Which categorical score values count as a pass.
            Defaults to Inspect's ``C``; add ``"P"`` to count partial credit.
        numeric_threshold: The bar for a numeric score. Reading a log whose
            scorer is numeric without this raises, rather than assuming one.
        epochs: What to do when a sample was run more than once. Required for
            a multi-epoch log, because there is no answer that is right in
            every case and picking one silently would misstate the precision.
            ``"rows"`` keeps every epoch as its own row sharing one
            ``item_id``, which is the honest shape and which
            :func:`evalpower.analyze` does not yet accept, so it is for your
            own clustered analysis. ``"first"`` keeps the first epoch of each
            sample: fewer items, genuinely independent. ``"separate"`` folds
            the epoch into ``item_id`` and treats each run as its own item,
            which overstates precision and is offered only because a caller
            who wants it should not have to fake it.

    Returns:
        A frame with ``item_id``, ``dimension`` and ``passed`` columns, ready
        for :func:`evalpower.analyze`. One row per (sample, epoch): repeated
        epochs share an ``item_id``, so the pooled estimate can see that its
        rows are not independent.

    Raises:
        InspectLogError: if the log cannot be read, names no scorer when one
            is needed, holds no gradable rows, or has several epochs and no
            ``epochs`` policy.
    """
    path = Path(path)
    if epochs not in (None, "rows", "first", "separate"):
        raise InspectLogError("epochs must be 'rows', 'first' or 'separate', got {0!r}".format(epochs))
    if dimension_from not in ("scorer", "metadata"):
        raise InspectLogError("dimension_from must be 'scorer' or 'metadata', got {0!r}".format(dimension_from))
    if dimension_from == "metadata" and not metadata_key:
        raise InspectLogError("dimension_from='metadata' needs a metadata_key")

    summaries = _summaries(path)
    if not summaries:
        raise InspectLogError("{0} holds no samples".format(path))

    available = set()
    for sample in summaries:
        scores = sample.get("scores") or {}
        if isinstance(scores, dict):
            available.update(scores.keys())
    if not available:
        raise InspectLogError(
            "{0} holds {1} samples but none of them carries a score; the run probably did not "
            "finish scoring".format(path, len(summaries))
        )
    if scorer is None:
        if len(available) > 1:
            raise InspectLogError(
                "{0} has several scorers ({1}); pass scorer= to choose one".format(
                    path, ", ".join(sorted(available))
                )
            )
        scorer = sorted(available)[0]
    elif scorer not in available:
        raise InspectLogError(
            "{0} has no scorer {1!r}; it has {2}".format(path, scorer, ", ".join(sorted(available)))
        )

    # item_id is the unit of independence, and ids reach this frame as
    # strings. str() would read the integer 1 and the string "1" as one item
    # while reading 1 and 1.0 as two: a collision invents clustering that is
    # not there, a split hides clustering that is. Real Inspect logs use one
    # id type throughout, so rather than mangling every id to be safe, a log
    # that mixes them is refused.
    id_types = {type(sample["id"]).__name__ for sample in summaries if sample.get("id") is not None}
    if len(id_types) > 1:
        raise InspectLogError(
            "{0} mixes sample id types ({1}); item_id is the unit of independence here and two "
            "ids of different types could collide once both are text".format(
                path, ", ".join(sorted(id_types))
            )
        )

    seen_epochs = {sample.get("epoch") for sample in summaries if sample.get("epoch") is not None}
    if len(seen_epochs) > 1 and epochs is None:
        raise InspectLogError(
            "{0} ran {1} epochs, so each sample was scored more than once and the repeats are not "
            "independent observations. There is no single right way to handle that, so say which "
            "you want: epochs='first' analyses one run per sample (fewer items, genuinely "
            "independent), epochs='rows' keeps every run as a row sharing one item_id (the honest "
            "shape, for your own clustered analysis), epochs='separate' treats each run as its own "
            "item (which overstates precision).".format(path, len(seen_epochs))
        )
    first_epoch = min(seen_epochs) if seen_epochs else None

    rows: List[Dict[str, Any]] = []
    dropped = {
        "not scored by this scorer": 0,
        "score is not a single gradable value": 0,
        "no such metadata key": 0,
        "from a later epoch": 0,
    }
    for sample in summaries:
        if epochs == "first" and first_epoch is not None and sample.get("epoch") != first_epoch:
            dropped["from a later epoch"] += 1
            continue

        scores = sample.get("scores") or {}
        if not isinstance(scores, dict):
            raise InspectLogError(
                "{0} has a sample whose 'scores' is {1}, not an object; this is not an Inspect "
                "summaries record".format(path, type(scores).__name__)
            )
        score = scores.get(scorer)
        if score is None:
            dropped["not scored by this scorer"] += 1
            continue
        value = score.get("value") if isinstance(score, dict) else score
        passed = _passed_from_value(value, correct_values, numeric_threshold, scorer, path)
        if passed is None:
            dropped["score is not a single gradable value"] += 1
            continue

        if dimension_from == "scorer":
            dimension = scorer
        else:
            metadata = sample.get("metadata") or {}
            if not isinstance(metadata, dict):
                raise InspectLogError(
                    "{0} has a sample whose 'metadata' is {1}, not an object".format(
                        path, type(metadata).__name__
                    )
                )
            if metadata_key not in metadata:
                dropped["no such metadata key"] += 1
                continue
            dimension = str(metadata[metadata_key])

        if "id" not in sample or sample["id"] is None:
            # item_id is the unit of independence. A sample with no identity
            # cannot be placed in that structure, and manufacturing one would
            # merge unrelated samples into a single item -- corrupting exactly
            # the signal this reader exists to preserve.
            raise InspectLogError(
                "{0} has a sample with no id; item_id is the unit of independence here and "
                "cannot be invented".format(path)
            )

        rows.append(
            {
                # Deliberately without the epoch: repeated epochs are repeated
                # observations of one item, and collapsing them into distinct
                # ids would hide that the rows are not independent.
                "item_id": (
                    "{0}#epoch{1}".format(sample["id"], sample.get("epoch"))
                    if epochs == "separate"
                    else str(sample["id"])
                ),
                "dimension": dimension,
                "passed": passed,
            }
        )

    if not rows:
        raise InspectLogError(
            "{0} produced no gradable rows for scorer {1!r}{2}".format(
                path,
                scorer,
                "" if dimension_from == "scorer" else " with metadata key {0!r}".format(metadata_key),
            )
        )

    # A dropped sample is not a neutral event for this package. It shrinks the
    # n every interval is computed from, and because the dropped rows are
    # rarely a random subset it moves the rate too. Saying nothing would let a
    # 200 sample log report as 120 items with a tight interval and no hint.
    total_dropped = sum(dropped.values())
    if total_dropped:
        detail = ", ".join(
            "{0} {1}".format(count, reason) for reason, count in sorted(dropped.items()) if count
        )
        warnings.warn(
            "{0}: read {1} of {2} samples for scorer {3!r}; dropped {4} ({5}). The intervals below "
            "are computed from what was read, not from the whole log.".format(
                path, len(rows), len(summaries), scorer, total_dropped, detail
            ),
            stacklevel=2,
        )

    frame = pd.DataFrame.from_records(rows)
    frame.attrs["inspect_log"] = {
        "path": str(path),
        "scorer": scorer,
        "samples_in_log": len(summaries),
        "rows_read": len(rows),
        "dropped": {reason: count for reason, count in dropped.items() if count},
    }
    return frame


def summarize_inspect_log(path: Any) -> Dict[str, Any]:
    """Return what a log holds, for a caller deciding how to read it.

    Args:
        path: Path to a ``.eval`` file.

    Returns:
        A dict with the task name, the model, the sample and epoch counts, and
        the scorers present.

    Raises:
        InspectLogError: if the log cannot be read.
    """
    path = Path(path)
    summaries = _summaries(path)
    header: Dict[str, Any] = {}
    header_unreadable = False
    try:
        header = json.loads(_read_member(path, _HEADER))
    except (InspectLogError, ValueError):
        header_unreadable = True
    evaluation = header.get("eval") or {}
    epochs: Iterable[Any] = {sample.get("epoch") for sample in summaries}
    return {
        "task": evaluation.get("task"),
        "model": evaluation.get("model"),
        "status": header.get("status"),
        "samples": len(summaries),
        "distinct_items": len({sample.get("id") for sample in summaries}),
        "epochs": sorted(epoch for epoch in epochs if epoch is not None),
        "scorers": scorers_in_log(path),
        "header_unreadable": header_unreadable,
    }
