"""stdio entry point for the DP querying server: `python -m mcp_server`.

Loads the dataset policy, ingests the data, resolves the single stdio principal, and runs
the FastMCP server over stdio. This is the process Claude Desktop launches; no
ANTHROPIC_API_KEY is needed, because the connecting agent is the intelligence and the
structured tools go straight to the trusted pipeline.

Environment:
  DP_POLICY        path to an owner-authored policy YAML (else the built-in Adult policy).
  BUDGET_DB_PATH   persisted budget file (default data/budget.db - the same convention as
                   the HTTP service, so both front ends share one ledger per identity).
  DP_IDENTITY      the single principal this stdio session acts as (default "demo").

Ingestion is fail-closed: if the data cannot be loaded the process exits before any
server is exposed. Nothing here writes to stdout - that is the MCP wire.
"""

import os
from pathlib import Path

from api.data import REPO_ROOT, build_adult_policy
from api.policy import DEFAULT_IDENTITY
from datasets.ingest import load_dataset
from datasets.loader import load_policy
from identity.resolver import ConfigIdentity
from mcp_server.server import create_server

DEFAULT_BUDGET_DB = REPO_ROOT / "data" / "budget.db"


def _load_policy():
    """The owner-authored policy YAML if DP_POLICY is set, else the built-in Adult policy.
    The schema is always the owner's declaration, never inferred from the data."""
    policy_path = os.environ.get("DP_POLICY")
    if policy_path:
        return load_policy(policy_path)
    return build_adult_policy()


def main() -> None:
    policy = _load_policy()
    loaded = load_dataset(policy)  # fail-closed: raises before the server exists
    store_path = Path(os.environ.get("BUDGET_DB_PATH", DEFAULT_BUDGET_DB))
    store_path.parent.mkdir(parents=True, exist_ok=True)
    identity = ConfigIdentity(os.environ.get("DP_IDENTITY", DEFAULT_IDENTITY)).resolve()
    server = create_server(
        policy,
        loaded.conn,
        store_path,
        identity=identity,
        delta=loaded.delta,
    )
    server.run("stdio")


if __name__ == "__main__":
    main()
