"""Validation policy knobs. All values are dataset-independent integers with sensible
defaults, so switching datasets means swapping the Schema, not retuning these."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ValidationConfig:
    max_groups: int = 50   # cap on a histogram's declared bin count
    max_filters: int = 3   # cap on ANDed predicates, to bound filter narrowing
