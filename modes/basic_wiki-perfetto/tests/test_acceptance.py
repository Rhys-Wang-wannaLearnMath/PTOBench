import copy
import importlib
import json
from pathlib import Path

import pytest

acceptance = importlib.import_module("modes.basic_wiki-perfetto.acceptance")


ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "modes/basic_wiki-perfetto/reports/acceptance/stage2/offline_tool_flow.json"


@pytest.fixture
def evidence():
    return json.loads(EVIDENCE.read_text())


def test_offline_uptake_evidence_checks_each_layer(evidence):
    result = acceptance.validate_uptake(evidence)
    assert result["status"] == "passed"
    assert result["identity"]["trace_sha256"] == evidence["trace_sha256"]
    assert result["candidate_edit_after_first_pass"] is True


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("calls", 0, "model_issued"), False, "model-issued"),
        (("calls", 1, "status"), "error", "successful render_swimlane"),
        (("calls", 1, "trace_sha256"), "0" * 64, "identity"),
        (("image_read", "status"), "failed", "native Pi image read"),
        (("raw_artifacts", 0, "sha256"), "0" * 64, "changed"),
        (("event_order", 3, "kind"), "perfetto_query", "ordering"),
    ],
)
def test_uptake_checker_rejects_one_failed_layer(evidence, path, value, message):
    mutated = copy.deepcopy(evidence)
    target = mutated
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(acceptance.AcceptanceError, match=message):
        acceptance.validate_uptake(mutated)
