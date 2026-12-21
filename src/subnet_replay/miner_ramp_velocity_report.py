"""Ramp-velocity report for newly admitted miners (pure stdlib).

Miners are identified only by neutral slot IDs of the form ``slot-<digits>``
(for example ``slot-007``), so the report never carries operator identities.

Inputs
    :class:`SlotAdmission` marks when a slot was admitted to the subnet.
    :class:`BidEvent` records one bid by any slot (admitted or incumbent) and
    whether it was accepted.

For every admitted slot, :func:`build_miner_ramp_velocity_report` derives:

``time_to_first_bid_s``
    Seconds from admission to the slot's first bid, ``None`` without bids.
``time_to_first_acceptance_s``
    Seconds from admission to the slot's first accepted bid, ``None`` without
    acceptances.
``win_share``
    The slot's accepted bids divided by all accepted bids (from every slot,
    incumbents included) inside the rolling window ``(as_of_s - window_s,
    as_of_s]``; ``None`` when nobody won in the window.  The window defaults
    to 24 hours.

Events and admissions after ``as_of_s`` are ignored, rows are ordered by slot
ID and :meth:`MinerRampVelocityReport.render` emits Markdown, so identical
inputs always yield identical output.
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_WINDOW_S",
    "BidEvent",
    "MinerRampVelocityReport",
    "SlotAdmission",
    "SlotRampVelocity",
    "build_miner_ramp_velocity_report",
]

DEFAULT_WINDOW_S = 24 * 3600.0
SIGNATURE = "The Ormas team"

_SLOT_ID = re.compile(r"slot-[0-9]+")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_slot_id(slot_id: Any) -> None:
    if not isinstance(slot_id, str) or not _SLOT_ID.fullmatch(slot_id):
        raise ValueError(f"slot_id must look like 'slot-<digits>', got {slot_id!r}")


def _check_timestamp(name: str, value: Any) -> None:
    if not _is_number(value):
        raise TypeError(f"{name} must be an int or float, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


@dataclass(frozen=True)
class SlotAdmission:
    """A slot admitted to the subnet at ``admitted_at_s`` (epoch seconds)."""

    slot_id: str
    admitted_at_s: float

    def __post_init__(self) -> None:
        _check_slot_id(self.slot_id)
        _check_timestamp("admitted_at_s", self.admitted_at_s)


@dataclass(frozen=True)
class BidEvent:
    """One bid placed by ``slot_id`` at ``at_s``; ``accepted`` marks a win."""

    slot_id: str
    at_s: float
    accepted: bool

    def __post_init__(self) -> None:
        _check_slot_id(self.slot_id)
        _check_timestamp("at_s", self.at_s)
        if not isinstance(self.accepted, bool):
            raise TypeError(f"accepted must be a bool, got {type(self.accepted).__name__}")


@dataclass(frozen=True)
class SlotRampVelocity:
    """Ramp metrics of one newly admitted slot."""

    slot_id: str
    admitted_at_s: float
    time_to_first_bid_s: float | None
    time_to_first_acceptance_s: float | None
    window_bids: int
    window_wins: int
    window_total_wins: int

    @property
    def win_share(self) -> float | None:
        """Share of all wins in the window, ``None`` when nobody won."""
        return self.window_wins / self.window_total_wins if self.window_total_wins else None


@dataclass(frozen=True)
class MinerRampVelocityReport:
    """Ramp metrics per admitted slot, ordered by slot ID."""

    as_of_s: float
    window_s: float
    slots: tuple[SlotRampVelocity, ...]

    def render(self) -> str:
        """Render the report as Markdown ending with a newline."""
        lines = [
            f"# Miner ramp velocity (as of {self.as_of_s:.0f}, window {self.window_s / 3600:g}h)",
            "",
            "| Slot | First bid | First acceptance | Window bids | Window wins | Win share |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in self.slots:
            lines.append(
                f"| {row.slot_id} | {_duration(row.time_to_first_bid_s)} "
                f"| {_duration(row.time_to_first_acceptance_s)} | {row.window_bids} "
                f"| {row.window_wins} | {_percent(row.win_share)} |"
            )
        lines += ["", f"Prepared by {SIGNATURE}."]
        return "\n".join(lines) + "\n"


def build_miner_ramp_velocity_report(
    admissions: Iterable[SlotAdmission],
    events: Iterable[BidEvent],
    *,
    as_of_s: float,
    window_s: float = DEFAULT_WINDOW_S,
) -> MinerRampVelocityReport:
    """Compute ramp metrics for every slot admitted at or before ``as_of_s``.

    Raises :class:`ValueError` when ``as_of_s`` is not finite, ``window_s`` is
    not a finite number > 0, a slot is admitted twice, or an admitted slot has
    a bid before its admission.  Raises :class:`TypeError` when ``admissions``
    or ``events`` hold items of the wrong type.
    """
    _check_timestamp("as_of_s", as_of_s)
    if not _is_number(window_s) or not math.isfinite(window_s) or window_s <= 0:
        raise ValueError(f"window_s must be a finite number > 0, got {window_s!r}")

    admitted: dict[str, float] = {}
    for index, admission in enumerate(_items(admissions, "admissions")):
        if not isinstance(admission, SlotAdmission):
            raise TypeError(
                f"admission {index}: expected SlotAdmission, got {type(admission).__name__}"
            )
        if admission.slot_id in admitted:
            raise ValueError(f"slot {admission.slot_id} is admitted more than once")
        admitted[admission.slot_id] = admission.admitted_at_s

    window_start = as_of_s - window_s
    first_bid: dict[str, float] = {}
    first_win: dict[str, float] = {}
    window_bids: dict[str, int] = {}
    window_wins: dict[str, int] = {}
    total_wins = 0
    for index, event in enumerate(_items(events, "events")):
        if not isinstance(event, BidEvent):
            raise TypeError(f"event {index}: expected BidEvent, got {type(event).__name__}")
        admitted_at = admitted.get(event.slot_id)
        if admitted_at is not None and event.at_s < admitted_at:
            raise ValueError(
                f"event {index}: slot {event.slot_id} bid at {event.at_s!r} "
                f"before its admission at {admitted_at!r}"
            )
        if event.at_s > as_of_s:
            continue
        slot = event.slot_id
        first_bid[slot] = min(first_bid.get(slot, event.at_s), event.at_s)
        if event.accepted:
            first_win[slot] = min(first_win.get(slot, event.at_s), event.at_s)
        if event.at_s > window_start:
            window_bids[slot] = window_bids.get(slot, 0) + 1
            if event.accepted:
                window_wins[slot] = window_wins.get(slot, 0) + 1
                total_wins += 1

    slots = tuple(
        SlotRampVelocity(
            slot_id=slot,
            admitted_at_s=admitted_at,
            time_to_first_bid_s=_elapsed(admitted_at, first_bid.get(slot)),
            time_to_first_acceptance_s=_elapsed(admitted_at, first_win.get(slot)),
            window_bids=window_bids.get(slot, 0),
            window_wins=window_wins.get(slot, 0),
            window_total_wins=total_wins,
        )
        for slot, admitted_at in sorted(admitted.items())
        if admitted_at <= as_of_s
    )
    return MinerRampVelocityReport(as_of_s=as_of_s, window_s=window_s, slots=slots)


def _items(values: Any, name: str) -> Iterable[Any]:
    if values is None or isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable")
    return values


def _elapsed(start: float, end: float | None) -> float | None:
    return None if end is None else end - start


def _duration(seconds: float | None) -> str:
    return "n/a" if seconds is None else f"{seconds:.1f}s"


def _percent(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate * 100:.1f}%"
