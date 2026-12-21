"""Agreement calibration between a shadow review lane and a primary review lane.

Each review item carries an ``item`` id, a ``primary`` verdict and a ``shadow``
verdict. Verdicts are ``"accept"`` or ``"reject"`` (case-insensitive strings) or
``bool`` (``True`` means accept). Items may be mappings or objects with those
attributes; an optional ``category`` labels the item for disagreement
breakdowns (default ``"uncategorized"``). Item ids must be unique.

The report holds the confusion counts, observed agreement, Cohen kappa,
disagreement categories and false-accept rates. The primary lane is the
reference: the shadow false-accept rate is the share of primary rejects that
the shadow lane accepted. The primary false-accept rate is the mirror view:
the share of shadow rejects that the primary lane accepted. Rates with an
empty denominator are ``None``. Standard library only.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable

ACCEPT = "accept"
REJECT = "reject"
SHADOW_ONLY_ACCEPT = "shadow_accept_primary_reject"
PRIMARY_ONLY_ACCEPT = "primary_accept_shadow_reject"
DEFAULT_CATEGORY = "uncategorized"


@dataclass(frozen=True)
class AgreementReport:
    total: int
    both_accept: int
    both_reject: int
    shadow_only_accept: int
    primary_only_accept: int
    observed_agreement: float | None
    expected_agreement: float | None
    cohen_kappa: float | None
    shadow_false_accept_rate: float | None
    primary_false_accept_rate: float | None
    disagreement_kinds: dict
    disagreement_categories: dict


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _verdict(value: Any) -> str:
    if isinstance(value, bool):
        return ACCEPT if value else REJECT
    if isinstance(value, str) and value.strip().lower() in (ACCEPT, REJECT):
        return value.strip().lower()
    raise ValueError(f"invalid verdict: {value!r}")


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def build_report(items: Iterable[Any]) -> AgreementReport:
    seen = set()
    ba = br = sa = pa = 0
    kinds: Counter = Counter()
    cats: Counter = Counter()
    for it in items:
        ident = _get(it, "item")
        if ident is None:
            raise ValueError("item id is required")
        if ident in seen:
            raise ValueError(f"duplicate item id: {ident!r}")
        seen.add(ident)
        p = _verdict(_get(it, "primary"))
        s = _verdict(_get(it, "shadow"))
        if p == ACCEPT and s == ACCEPT:
            ba += 1
        elif p == REJECT and s == REJECT:
            br += 1
        else:
            if s == ACCEPT:
                sa += 1
                kind = SHADOW_ONLY_ACCEPT
            else:
                pa += 1
                kind = PRIMARY_ONLY_ACCEPT
            kinds[kind] += 1
            cat = _get(it, "category")
            cats[(str(cat) if cat is not None else DEFAULT_CATEGORY, kind)] += 1
    n = ba + br + sa + pa
    observed = expected = kappa = None
    if n:
        observed = (ba + br) / n
        p_acc = (ba + pa) / n
        s_acc = (ba + sa) / n
        expected = p_acc * s_acc + (1 - p_acc) * (1 - s_acc)
        if expected == 1:
            kappa = 1.0 if observed == 1 else None
        else:
            kappa = (observed - expected) / (1 - expected)
    return AgreementReport(
        total=n,
        both_accept=ba,
        both_reject=br,
        shadow_only_accept=sa,
        primary_only_accept=pa,
        observed_agreement=observed,
        expected_agreement=expected,
        cohen_kappa=kappa,
        shadow_false_accept_rate=_rate(sa, br + sa),
        primary_false_accept_rate=_rate(pa, br + pa),
        disagreement_kinds=dict(sorted(kinds.items())),
        disagreement_categories={
            f"{c}|{k}": v for (c, k), v in sorted(cats.items())
        },
    )
