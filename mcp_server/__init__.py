"""MCP surface for the DP gateway (MCP_DESIGN.md section 3.F) - querying plane only.

The client agent connecting over MCP is the untrusted query author. Everything in this
package is transport glue: the generated tool schemas steer the agent toward valid
queries, but the trusted validator/engine/accountant below AnalyticsService remain the
gate, and would behave identically against a fully compromised client.
"""
