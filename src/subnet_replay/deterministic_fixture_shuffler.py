"""Reproducible fixture shuffling and stratified train/validation splitting.

Replay fixtures from the public repo and the private repo are often mixed into
one corpus before a Graded evaluation run. This module orders and partitions
such corpora deterministically: every operation uses a private, seeded
``random.Random`` instance (never the global random state), so the same
fixtures and seed always yield the same result on any platform or process.

The stratified splitter keeps each category's share of the corpus as close as
possible to its share in both the train and validation splits.

The Ormas team
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Generic, Iterable, Mapping, TypeVar, Union

__all__ = ["StratifiedSplit", "shuffle_fixtures", "stratified_split"]

T = TypeVar("T")

Seed = Union[int, str]
CategoryKey = Union[str, Callable[[Any], str]]


@dataclass(frozen=True)
class StratifiedSplit(Generic[T]):
    """Result of :func:`stratified_split`."""

    train: tuple[T, ...]
    validation: tuple[T, ...]

    def category_counts(self, key: CategoryKey) -> dict[str, tuple[int, int]]:
        """Map each category to its ``(train, validation)`` fixture counts."""
        resolve = _resolver(key)
        counts: dict[str, list[int]] = {}
        for index, split in enumerate((self.train, self.validation)):
            for fixture in split:
                counts.setdefault(resolve(fixture), [0, 0])[index] += 1
        return {category: (c[0], c[1]) for category, c in sorted(counts.items())}


def _check_seed(seed: Seed) -> str:
    if isinstance(seed, bool) or not isinstance(seed, (int, str)):
        raise TypeError(f"seed must be an int or str, got {type(seed).__name__}")
    return str(seed)


def _as_list(fixtures: Iterable[T]) -> list[T]:
    if isinstance(fixtures, (str, bytes, Mapping)):
        raise TypeError("fixtures must be an iterable of fixtures, not a string or mapping")
    return list(fixtures)


def _resolver(key: CategoryKey) -> Callable[[Any], str]:
    """Build a function returning the string category of a fixture."""
    if isinstance(key, str):
        if not key:
            raise ValueError("category field name must be non-empty")

        def extract(fixture: Any) -> Any:
            if not isinstance(fixture, Mapping):
                raise TypeError(
                    f"fixture must be a mapping to use field {key!r}, got {type(fixture).__name__}"
                )
            if key not in fixture:
                raise KeyError(f"fixture is missing category field {key!r}")
            return fixture[key]

    elif callable(key):
        extract = key
    else:
        raise TypeError(f"key must be a field name or callable, got {type(key).__name__}")

    def resolve(fixture: Any) -> str:
        category = extract(fixture)
        if not isinstance(category, str):
            raise TypeError(f"category must be a str, got {type(category).__name__}")
        return category

    return resolve


def shuffle_fixtures(fixtures: Iterable[T], *, seed: Seed) -> list[T]:
    """Return a new list holding ``fixtures`` in a seeded pseudo-random order.

    The input is not mutated. The order depends only on the input order and
    ``seed``; it is unaffected by global random state or hash randomisation.
    """
    seed_text = _check_seed(seed)
    items = _as_list(fixtures)
    random.Random(seed_text).shuffle(items)
    return items


def stratified_split(
    fixtures: Iterable[T],
    *,
    key: CategoryKey,
    validation_fraction: float,
    seed: Seed,
) -> StratifiedSplit[T]:
    """Split ``fixtures`` into train and validation sets, stratified by category.

    ``key`` is either a mapping field name or a callable returning each
    fixture's string category. Within every category the fixtures are shuffled
    with a seed derived from ``seed`` and the category, and
    ``round_half_up(count * validation_fraction)`` of them go to validation;
    the rest go to train. Both splits are then shuffled so categories are
    interleaved. Every fixture lands in exactly one split.
    """
    if isinstance(validation_fraction, bool) or not isinstance(validation_fraction, (int, float)):
        raise TypeError(
            f"validation_fraction must be a number, got {type(validation_fraction).__name__}"
        )
    if not 0.0 <= validation_fraction <= 1.0:  # also rejects NaN
        raise ValueError("validation_fraction must be between 0 and 1 inclusive")
    seed_text = _check_seed(seed)
    resolve = _resolver(key)

    groups: dict[str, list[T]] = {}
    for fixture in _as_list(fixtures):
        groups.setdefault(resolve(fixture), []).append(fixture)

    train: list[T] = []
    validation: list[T] = []
    for category in sorted(groups):
        members = groups[category]
        random.Random(f"{seed_text}\x1fcategory\x1f{category}").shuffle(members)
        cut = min(len(members), math.floor(len(members) * validation_fraction + 0.5))
        validation.extend(members[:cut])
        train.extend(members[cut:])

    random.Random(f"{seed_text}\x1ftrain").shuffle(train)
    random.Random(f"{seed_text}\x1fvalidation").shuffle(validation)
    return StratifiedSplit(train=tuple(train), validation=tuple(validation))
