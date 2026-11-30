"""Independent, read-only checks for the Stage 2 Perfetto uptake evidence."""
from __future__ import annotations

import hashlib
from pathlib import Path


class AcceptanceError(ValueError):
    """Raised when a required evidence layer is absent or inconsistent."""


def _require(condition, message):
    if not condition:
        raise AcceptanceError(message)


def _successful_call(calls, name):
    matches = [call for call in calls if call.get("name") == name]
    _require(matches, f"model-issued {name} call is missing")
    successful = [call for call in matches if call.get("status") == "success"]
    _require(successful, f"Broker returned no successful {name} result")
    _require(any(call.get("model_issued") is True for call in successful),
             f"{name} is registered/Brokered but not proven model-issued")
    return successful[0]


def validate_uptake(evidence: dict) -> dict:
    """Validate each uptake layer and return a compact, serializable summary.

    The input is deliberately a normalized evidence record rather than a Pi
    transcript parser. A live collector can map native records into this shape;
    tests can mutate one layer without accidentally satisfying another.
    """
    registration = evidence.get("registration", {})
    _require(registration.get("complete") is True,
             "Perfetto tools are not completely registered")

    calls = evidence.get("calls", [])
    query = _successful_call(calls, "perfetto_query")
    render = _successful_call(calls, "render_swimlane")
    identity = ("profile_event_id", "trace_scope", "trace_sha256")
    _require(all(query.get(key) and render.get(key) for key in identity),
             "query/render identity fields are incomplete")
    _require(all(query[key] == render[key] for key in identity),
             "query/render Profile, scope, or Trace identity mismatches")

    image = evidence.get("image_read", {})
    _require(image.get("status") == "passed" and image.get("native_tool") == "read",
             "native Pi image read did not pass")
    _require(image.get("image_sha256") == render.get("screenshot_sha256"),
             "native image read does not identify the rendered PNG")
    image_path = Path(image.get("path", ""))
    _require(image_path.is_file(), "rendered PNG is unreadable")
    _require(image_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"),
             "rendered image is not a readable PNG")

    raw = evidence.get("raw_artifacts", [])
    _require(raw, "raw Profile artifact evidence is missing")
    raw_summary = []
    for artifact in raw:
        path = Path(artifact.get("path", ""))
        _require(path.is_file() and path.stat().st_size >= 0,
                 f"raw Profile artifact is unreadable: {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        _require(artifact.get("readable") is True and actual == artifact.get("sha256"),
                 f"raw Profile artifact changed or was not read: {path}")
        raw_summary.append({"path": str(path), "sha256": actual})

    order = evidence.get("event_order", [])
    first_edit = next((i for i, event in enumerate(order)
                       if event.get("kind") == "candidate_edit"), None)
    _require(first_edit is not None, "Candidate edit ordering is not recorded")
    required = {"perfetto_query", "render_swimlane", "native_read"}
    positions = {event.get("kind"): i for i, event in enumerate(order)}
    _require(required <= positions.keys(), "required first-pass event is missing")
    _require(all(positions[kind] < first_edit for kind in required),
             "Candidate edit occurred before the required Perfetto first pass")

    return {
        "status": "passed",
        "registration": {"complete": True},
        "model_issued": ["perfetto_query", "render_swimlane"],
        "identity": {key: query[key] for key in identity},
        "image_read": {"status": "passed", "image_sha256": image["image_sha256"]},
        "raw_artifacts": raw_summary,
        "candidate_edit_after_first_pass": True,
    }
