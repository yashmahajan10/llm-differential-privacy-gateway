"""Identity resolution (section 3.E) - the seam that turns a transport's request
context into the identity component of the budget key.

Budget is keyed to (identity, epoch, dataset_id) and persisted; the identity here is
that key's identity. It is deliberately NOT the transport session: reconnecting or
re-authing the same principal must resume the same depleted budget (the anti-reset
guarantee, restated for every transport). A resolver reads whatever the transport
authenticated and returns a stable principal string; the surface above it never learns
which transport authenticated the caller.

For the demo transports (FastAPI, stdio) the identity is either a fixed configured
principal or an X-Identity header defaulting to that principal - honest, spoofable
placeholders. The OAuth-subject resolver that closes the header-spoofing hole is
documented future work for a remote/multi-tenant transport; it reads a verified token's
'sub' claim behind this same contract.
"""

from __future__ import annotations

from typing import Any, Protocol


class IdentityResolver(Protocol):
    def resolve(self, ctx: Any) -> str:
        """Return the stable principal string for `ctx` (a transport request context)."""


class ConfigIdentity:
    """A single fixed principal from launch config/env - the stdio/single-tenant case:
    one owner-operator, one identity, regardless of request context."""

    def __init__(self, principal: str) -> None:
        self._principal = principal

    def resolve(self, ctx: Any = None) -> str:
        return self._principal


class HeaderIdentity:
    """Identity from a request header (default X-Identity), falling back to a configured
    principal when the header is absent. This makes the existing FastAPI demo behavior
    explicit: a caller may name an identity for multi-identity testing, but the header is
    trivially spoofable, so this is a demo/dev convenience, not an authentication
    boundary. The OAuth-subject resolver replaces it for real deployments (future work)."""

    def __init__(self, default: str, header: str = "x-identity") -> None:
        self._default = default
        self._header = header.lower()

    def resolve(self, ctx: Any) -> str:
        # ctx is a request-like object exposing case-insensitive .headers (a Starlette
        # Request). Reading the header here rather than via a per-handler Header() param
        # keeps identity resolution one testable seam instead of a scatter of reads.
        headers = getattr(ctx, "headers", None)
        if headers is None:
            return self._default
        value = headers.get(self._header)
        return value if value else self._default
