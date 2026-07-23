# Security Policy

Noisegate is a portfolio/showcase project that demonstrates a differential-privacy trust
boundary in front of an untrusted LLM. It is **not** a hardened production service and
should not be pointed at real regulated data (PHI, or PII under a compliance regime). The
threat model, adversaries, and known limitations are documented in full in
[DESIGN.md](./DESIGN.md) — the threat model in section 3 and the randomness / side-channel
note in section 5.5.

## Documented, deliberate limitations (not undisclosed vulnerabilities)

These are stated openly in the design and README; please do not report them as new issues:

- **Demo identity is a placeholder.** The demo transports serve a single local principal.
  Identity is bound at launch (the stdio MCP server) or read from a spoofable `X-Identity`
  header (the HTTP demo) — an honest placeholder, not an authentication boundary. Verified
  multi-tenant identity (an OAuth subject) is documented future work.
- **Floating-point noise side channel.** The Laplace sampler inherits the known
  least-significant-bit side channel of naive floating-point DP (Mironov, CCS 2012). It is
  out of scope for the showcase and documented in DESIGN.md section 5.5, along with the
  standard remediation (a discrete/snapping mechanism).

## Reporting a vulnerability

If you believe you have found a privacy or security issue that is **not** already covered
above, please report it privately rather than opening a public issue:

- Preferred: **Security → Report a vulnerability** on this repository (GitHub private
  vulnerability reporting).
- Or email the maintainer: mahajan.yash179@gmail.com.

This is a personal project, so responses are best-effort. Thank you for reporting responsibly.
