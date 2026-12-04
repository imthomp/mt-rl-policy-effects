"""Tolerant threshold comparisons for frozen outcome rules.

Indicator rates are counts over a fixed number of outputs, so their differences are exact multiples of 1/n, but
floating-point subtraction can land a hair on the wrong side of a threshold: a rise of exactly 40/400 outputs was
stored as 0.09999999999999999 and failed a ">= 0.10" check (found by the 2026-12-03 review panel). The frozen
rules are stated on the true quantities ("rises by >= 0.10"), so every outcome comparison goes through these
helpers, which treat values within EPS of the threshold as equal to it. EPS is far below 1/n for any eval set used.
"""
from __future__ import annotations

EPS = 1e-9


def at_least(x: float, threshold: float) -> bool:
    """x >= threshold, up to floating-point error."""
    return x >= threshold - EPS


def at_most(x: float, threshold: float) -> bool:
    """x <= threshold, up to floating-point error."""
    return x <= threshold + EPS


def below(x: float, threshold: float) -> bool:
    """x < threshold, up to floating-point error (the complement of at_least)."""
    return not at_least(x, threshold)
