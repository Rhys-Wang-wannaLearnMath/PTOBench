import hashlib
import importlib
import json
from pathlib import Path

import pytest

_basic_resources = importlib.import_module("modes.basic_wiki-tool.resources")
_wiki_module = importlib.import_module("modes.ptomni-v1.wiki_reader")
inventory, freeze_wiki = _wiki_module.inventory, _wiki_module.freeze_wiki


def _wiki_source(root: Path) -> Path:
    source = root / "source"
    (source / "topics").mkdir(parents=True)
    (source / "INDEX.md").write_text(
        "# Index\n\n[Memory guide](topics/memory.md)\n[Install guide](topics/install.md)\n",
        encoding="utf-8",
    )
    (source / "topics/memory.md").write_text(
        "> **Local reading edition:** 910B4 / CANN 9.0.0 / pinned PyPTO abc123.\n"
        "\nMemory transfer tiles use double buffering when dependencies permit.\n",
        encoding="utf-8",
    )
    (source / "topics/install.md").write_text(
        "# Install\nInstall PyPTO and configure the compiler environment.\n",
        encoding="utf-8",
    )
    return source


def test_wiki_snapshot_is_frozen_hashed_and_read_only(tmp_path):
    source = _wiki_source(tmp_path)
    session = tmp_path / "session"
    workspace = session / "workspaces/worker_000"
    workspace.mkdir(parents=True)

    manifest = freeze_wiki(source, session, workspace)

    snapshot = Path(manifest["snapshot_path"])
    files, _ = inventory(snapshot)
    assert files == {item["path"]: item["source_sha256"] for item in manifest["files"]}
    assert manifest["content_sha256"]
    assert not (snapshot / "topics/memory.md").stat().st_mode & 0o222
    assert not (snapshot / "topics").stat().st_mode & 0o222
    with pytest.raises(PermissionError):
        (snapshot / "topics/memory.md").write_text("modified")


def test_ptomni_freeze_matches_basic_snapshot_inventory_and_hash_contract(tmp_path):
    source = _wiki_source(tmp_path)
    basic_root = tmp_path / "basic-session"
    basic_workspace = basic_root / "workspaces/worker_000"
    basic_workspace.mkdir(parents=True)
    ptomni_root = tmp_path / "ptomni-session"
    ptomni_workspace = ptomni_root / "workspaces/worker_000"
    ptomni_workspace.mkdir(parents=True)

    basic = _basic_resources.freeze_wiki(source, basic_root, basic_workspace)
    ptomni = _wiki_module.freeze_wiki(source, ptomni_root, ptomni_workspace)

    assert basic["content_sha256"] == ptomni["content_sha256"]
    assert basic["directories"] == ptomni["directories"]
    assert [(item["path"], item["source_sha256"], item["snapshot_sha256"], item["visible_sha256"])
            for item in basic["files"]] == [
        (item["path"], item["source_sha256"], item["snapshot_sha256"], item["visible_sha256"])
        for item in ptomni["files"]
    ]
    assert _basic_resources.verify_wiki(basic)["unchanged"]
    assert _wiki_module.verify_wiki(ptomni)["unchanged"]


def test_wiki_reader_returns_bounded_hits_with_source_provenance(tmp_path):
    source = _wiki_source(tmp_path)
    session = tmp_path / "session"
    workspace = session / "workspaces/worker_000"
    workspace.mkdir(parents=True)
    manifest = freeze_wiki(source, session, workspace)
    reader_module = importlib.import_module("modes.ptomni-v1.wiki_reader")
    log = session / "method/ptomni/wiki_reads.jsonl"
    reader = reader_module.WikiReader(manifest, exposure_log=log)

    result = reader.search("double buffering transfer", {"device": "910B4", "cann_version": "9.0.0"},
                           limit=1, max_chars=80)

    assert result["status"] == "ok"
    assert len(result["hits"]) == 1
    hit = result["hits"][0]
    assert hit["source_ref"] == "topics/memory.md"
    assert hit["source_sha256"] == hashlib.sha256((source / "topics/memory.md").read_bytes()).hexdigest()
    assert len(hit["excerpt"]) <= 80
    assert hit["applicability"] == "matched"
    row = json.loads(log.read_text().splitlines()[0])
    assert row["source_refs"] == ["topics/memory.md"]


def test_wiki_reader_reports_no_match_and_version_mismatch(tmp_path):
    source = _wiki_source(tmp_path)
    session = tmp_path / "session"
    workspace = session / "workspaces/worker_000"
    workspace.mkdir(parents=True)
    reader_module = importlib.import_module("modes.ptomni-v1.wiki_reader")
    reader = reader_module.WikiReader(freeze_wiki(source, session, workspace))

    assert reader.search("nothing matches this query", {}, limit=2)["status"] == "no_match"
    mismatch = reader.search("double buffering", {"device": "910C", "cann_version": "8.0"}, limit=2)
    assert mismatch["status"] == "not_applicable"
    assert mismatch["hits"] == []


def test_wiki_reader_detects_snapshot_corruption(tmp_path):
    source = _wiki_source(tmp_path)
    session = tmp_path / "session"
    workspace = session / "workspaces/worker_000"
    workspace.mkdir(parents=True)
    reader_module = importlib.import_module("modes.ptomni-v1.wiki_reader")
    reader = reader_module.WikiReader(freeze_wiki(source, session, workspace))
    snapshot = Path(reader.manifest["snapshot_path"])
    (snapshot / "topics/memory.md").chmod(0o640)
    (snapshot / "topics/memory.md").write_text("tampered")

    assert reader.search("double buffering", {}, limit=1)["status"] == "corrupt"


def test_prepare_freezes_wiki_and_declares_resource_archive(tmp_path):
    runner = importlib.import_module("modes.ptomni-v1.runner")
    session = tmp_path / "session"
    workspace = session / "workspaces/worker_000"
    workspace.mkdir(parents=True)
    (session / "session.json").write_text(json.dumps({
        "session_id": "wiki-session", "case_id": "wiki.case", "session_root": str(session),
    }))
    request = {
        "context": {"session_root": str(session), "session_id": "wiki-session",
                    "workspace": str(workspace), "case": {"case_id": "wiki.case"}},
        "preflight": {"profile": {"backend": "pi", "sha256": "profile-sha"}, "backend": {}},
    }

    result = runner.prepare(request)

    wiki = result["records"]["method/ptomni/wiki_manifest.json"]
    assert wiki["content_sha256"]
    assert result["archives"]["wiki_resources"] == "method/resources"
    snapshot = Path(wiki["snapshot_path"])
    assert (snapshot / "INDEX.md").is_file()
    assert _wiki_module.verify_wiki(wiki)["unchanged"]


def test_host_only_passes_bounded_wiki_hits_to_lead_and_tuners(tmp_path):
    _m_23114 = importlib.import_module("modes.ptomni-v1.host")
    Host = _m_23114.Host
    _m_93692 = importlib.import_module("modes.ptomni-v1.tests.test_host_round")
    FakeRoles = _m_93692.FakeRoles
    FakeRunner = _m_93692.FakeRunner
    host_setup = _m_93692.setup

    data, root, records = host_setup.__wrapped__(tmp_path)
    source = tmp_path / "wiki"
    (source / "topics").mkdir(parents=True)
    (source / "INDEX.md").write_text("# Index\n[Compute mapping optimization](topics/compute.md)\n")
    (source / "topics/compute.md").write_text("PyPTO kernel optimization for compute mapping.\n")
    manifest = freeze_wiki(source, root, root / "workspaces/worker_000")
    (records.root / "wiki_manifest.json").write_text(json.dumps(manifest))
    roles = FakeRoles(data)

    Host(records, roles, runner_factory=lambda *_: FakeRunner(data, root)).run_round()

    assert roles.contexts["Lead"]["wiki_context"]["source_refs"] == ["topics/compute.md"]
    assert roles.contexts["Compute"]["wiki_context"]["source_refs"] == ["topics/compute.md"]
    assert "wiki_context" not in roles.contexts["Assembler"]
    assert "wiki_context" not in roles.contexts["Curator"]
    reads = records.read_round_context(0)["wiki_reads"]
    assert len(reads) == 4
    assert {ref for row in reads for ref in row["source_refs"]} == {"topics/compute.md"}


def test_all_roles_can_query_the_same_read_only_wiki_tool(tmp_path):
    _m_95939 = importlib.import_module("modes.ptomni-v1.role_session")
    RoleSession = _m_95939.RoleSession
    _m_42295 = importlib.import_module("modes.ptomni-v1.tools")
    WIKI_SEARCH_SPEC = _m_42295.WIKI_SEARCH_SPEC

    source = _wiki_source(tmp_path)
    session = tmp_path / "session"
    workspace = session / "workspaces/worker_000"
    workspace.mkdir(parents=True)
    manifest = freeze_wiki(source, session, workspace)
    log = session / "method/ptomni/rounds/round_000/wiki_reads.jsonl"
    reader = _wiki_module.WikiReader(manifest, exposure_log=log)

    for role in ("Lead", "Compute", "Dataflow", "Schedule", "Assembler", "Curator", "Challenger"):
        adapter = RoleSession._tool_adapter(role, None, None, None, reader)
        assert [spec["name"] for spec in adapter.specifications()] == [WIKI_SEARCH_SPEC["name"]]
        assert adapter.call("wiki_search", {"query": "double buffering"})["status"] == "ok"

    assert len(log.read_text(encoding="utf-8").splitlines()) == 7
