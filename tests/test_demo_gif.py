"""Smoke test for the README chat-demo renderer (scripts/render_demo_gif.py).

The GIF is a demo, not load-bearing privacy code, so this does not assert on noised numbers.
It pins the two enforcement beats that would silently rot if a policy or a guard changed
underneath them: the three-answer patients budget must actually drain to a gate refusal, and
the narrow census slice must actually trip the narrowing guard. Those two callouts carry the
gate's real output; if either stops firing, the hero GIF quietly stops telling the truth it
claims to, and this catches it. It also confirms the conversation is bookended by title cards
and that the three inline chart cards it references exist on disk.
"""

from __future__ import annotations

import pytest

from api.data import DATA_FILE, build_adult_policy
from datasets.loader import load_policy
from scripts.render_demo_gif import (
    PATIENTS_POLICY,
    Callout,
    Chart,
    Title,
    _service,
    build_script,
)


@pytest.mark.skipif(not DATA_FILE.exists(), reason="census data not fetched")
def test_chat_script_drains_to_refusal_and_trips_the_guard(tmp_path):
    patients = _service(load_policy(str(PATIENTS_POLICY)), tmp_path / "patients")
    census = _service(build_adult_policy(), tmp_path / "census")

    steps = build_script(patients, census)

    titles = [s for s in steps if isinstance(s, Title)]
    charts = [s for s in steps if isinstance(s, Chart)]
    callouts = [s for s in steps if isinstance(s, Callout)]

    assert len(titles) == 2, "expected an open and a close title card"
    assert len(charts) == 3, "expected the diagnosis, sex and education chart cards"
    assert all(c.path.exists() for c in charts), "every inline chart PNG must exist on disk"

    assert any(c.kind == "refusal" for c in callouts), \
        "the three-answer budget must drain to a gate refusal"
    assert any("filter_narrowing" in c.text for c in callouts), \
        "the narrow census slice must trip the narrowing guard"
