"""Randomness sources for the Laplace mechanism — the section 5.5 correctness landmine.

The security of the mechanism rests entirely on the noise being *unpredictable*. The
running path MUST draw from a cryptographically appropriate, unseeded source. A seeded
or otherwise deterministic draw lets an attacker who knows the seed reproduce the noise
and subtract it off, recovering the true answer and voiding the entire guarantee.

There are two sources below — one unseeded for production, one seeded for tests only.
Both produce a uniform in the OPEN interval (0, 1) through the *same* transform, so the
sole difference between them is where the entropy comes from, which is exactly the
property the tests need to isolate.
"""

from __future__ import annotations

import random
import secrets
from typing import Protocol, runtime_checkable

# 53 bits fills a double's significand exactly.
_BITS = 53
_DENOM = (1 << _BITS) + 1


def _to_open_unit(bits: int) -> float:
    """Map an integer in [0, 2^53) into the OPEN interval (0, 1).

    Openness is not cosmetic: the Laplace inverse-CDF takes a log that diverges at the
    endpoints, so 0.0 and 1.0 must be unreachable. (bits+1)/(2^53+1) guarantees that.
    """
    return (bits + 1) / _DENOM


@runtime_checkable
class RandomSource(Protocol):
    """Anything that can yield a uniform draw in (0, 1)."""

    def uniform(self) -> float: ...


class SecretsSource:
    """Production source. Each draw comes from the OS CSPRNG via `secrets`; there is
    no seed and no way to reproduce a sequence, by design."""

    def uniform(self) -> float:
        return _to_open_unit(secrets.randbits(_BITS))


class SeededSource:
    """TEST-ONLY source. Deterministic given a seed, so tests can assert that the
    mechanism's empirical distribution matches the Laplace scale. Constructing this in
    the running path would void the guarantee — do not."""

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def uniform(self) -> float:
        return _to_open_unit(self._rng.getrandbits(_BITS))
