import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pto_wiki.pto_wiki_pipeline import workflow
from pto_wiki.pto_wiki_pipeline.workflow import (
    WorkflowError,
    read_env,
    validate_candidate,
    validate_manifest,
    validate_mapping,
    validate_source_map,
)


class WorkflowTests(unittest.TestCase):
    def test_manifest_hash_mismatch_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "doc.md"
            source.write_text("first", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "input_files": [{
                    "path": "doc.md",
                    "bytes": 5,
                    "sha256": hashlib.sha256(b"first").hexdigest(),
                }]
            }), encoding="utf-8")
            validate_manifest(manifest, root)
            source.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(WorkflowError, "differs from manifest"):
                validate_manifest(manifest, root)

    def test_env_parser_keeps_values_literal(self):
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text(
                "PTO_WIKI_AGENT=pi\n"
                "PTO_WIKI_MODEL=gpt-6-astra\n"
                "PTO_WIKI_REASONING=high\n"
                "PTO_WIKI_BASE_URL=https://api.aixuanhub.me/v1\n"
                "PTO_WIKI_API_KEY=$(touch marker)\n",
                encoding="utf-8",
            )
            values = read_env(env_file)
            self.assertEqual(values["PTO_WIKI_API_KEY"], "$(touch marker)")
            self.assertFalse((Path(directory) / "marker").exists())

    def test_validate_settings_accepts_pi_gpt6_astra_and_valid_base_url(self):
        settings = {
            "PTO_WIKI_AGENT": "pi",
            "PTO_WIKI_MODEL": "gpt-6-astra",
            "PTO_WIKI_REASONING": "high",
            "PTO_WIKI_BASE_URL": "https://slb-v1.api.fan/v1",
            "PTO_WIKI_API_KEY": "secret-token",
        }
        with patch.object(workflow, "find_pi_binary", return_value="/usr/local/bin/pi"):
            self.assertEqual(workflow.validate_settings(settings, require_key=True), "/usr/local/bin/pi")
        bad_url = {**settings, "PTO_WIKI_BASE_URL": "https://user:pass@example.com/v1"}
        with patch.object(workflow, "find_pi_binary", return_value="/usr/local/bin/pi"):
            with self.assertRaisesRegex(WorkflowError, "PTO_WIKI_BASE_URL"):
                workflow.validate_settings(bad_url, require_key=True)

    def test_materialize_pi_config_never_writes_raw_api_key(self):
        settings = {
            "PTO_WIKI_AGENT": "pi",
            "PTO_WIKI_MODEL": "gpt-6-astra",
            "PTO_WIKI_REASONING": "high",
            "PTO_WIKI_BASE_URL": "https://api.aixuanhub.me/v1",
            "PTO_WIKI_API_KEY": "sk-top-secret-never-on-disk",
        }
        with tempfile.TemporaryDirectory() as directory:
            config_dir = workflow.materialize_pi_config(Path(directory), settings)
            settings_json = json.loads((config_dir / "settings.json").read_text(encoding="utf-8"))
            models_raw = (config_dir / "models.json").read_text(encoding="utf-8")
            models_json = json.loads(models_raw)
            self.assertEqual(settings_json["defaultProvider"], "pto_wiki")
            self.assertEqual(settings_json["defaultModel"], "gpt-6-astra")
            self.assertEqual(settings_json["defaultThinkingLevel"], "high")
            provider = models_json["providers"]["pto_wiki"]
            self.assertEqual(provider["api"], "openai-responses")
            self.assertEqual(provider["apiKey"], "$PTO_WIKI_API_KEY")
            self.assertEqual(provider["baseUrl"], "https://api.aixuanhub.me/v1")
            model = provider["models"][0]
            self.assertEqual(model["id"], "gpt-6-astra")
            self.assertTrue(model["reasoning"])
            self.assertEqual(model["contextWindow"], 400000)
            self.assertEqual(model["compat"], {"supportsMaxOutputTokens": False})
            self.assertNotIn("sk-top-secret-never-on-disk", models_raw)

    def test_pi_command_enforces_stage_tools_and_write_guard(self):
        settings = {
            "PTO_WIKI_AGENT": "pi",
            "PTO_WIKI_MODEL": "gpt-6-astra",
            "PTO_WIKI_REASONING": "high",
            "PTO_WIKI_BASE_URL": "https://api.aixuanhub.me/v1",
            "PTO_WIKI_API_KEY": "secret",
        }
        ro_cmd = workflow.pi_command(
            "/bin/pi", settings, Path("/tmp/s1"), "read-only", "hello", write_guard=None
        )
        self.assertIn("--print", ro_cmd)
        self.assertIn("--tools", ro_cmd)
        self.assertEqual(ro_cmd[ro_cmd.index("--tools") + 1], "read,grep,find,ls")
        self.assertNotIn("--extension", ro_cmd)
        self.assertEqual(ro_cmd[-2:], ["--", "hello"])

        rw_cmd = workflow.pi_command(
            "/bin/pi", settings, Path("/tmp/s2"), "workspace-write", "go", write_guard=Path("/tmp/guard.mjs")
        )
        self.assertEqual(rw_cmd[rw_cmd.index("--tools") + 1], "read,write,edit,grep,find,ls,bash")
        self.assertIn("--extension", rw_cmd)
        self.assertEqual(rw_cmd[rw_cmd.index("--extension") + 1], "/tmp/guard.mjs")

    def test_extract_json_object_strips_markdown_code_fences(self):
        fenced = 'Here is the result:\n```json\n{"status": "pass", "findings": []}\n```\n'
        self.assertEqual(workflow.extract_json_object(fenced), {"status": "pass", "findings": []})
        plain = '{"status": "pass", "findings": []}'
        self.assertEqual(workflow.extract_json_object(plain), {"status": "pass", "findings": []})

    def test_tree_hash_detects_candidate_modification(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.md").write_text("v1", encoding="utf-8")
            h1 = workflow.tree_hash(root)
            (root / "a.md").write_text("v2", encoding="utf-8")
            h2 = workflow.tree_hash(root)
            self.assertNotEqual(h1, h2)

    def test_mapping_must_cover_each_manifest_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mapping.json"
            manifest = {"input_files": [{"path": "a.md"}, {"path": "b.md"}]}
            digest = "a" * 64
            path.write_text(json.dumps({
                "schema_version": 1,
                "manifest_sha256": digest,
                "topics": [{"id": "topic", "title": "Topic", "sources": ["a.md"]}],
            }), encoding="utf-8")
            with self.assertRaisesRegex(WorkflowError, "coverage mismatch"):
                validate_mapping(path, manifest, digest)

    def test_publish_keeps_previous_knowledge_base(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / "pypto_wiki"
            old.mkdir()
            (old / "README.md").write_text("old", encoding="utf-8")
            pipeline = root / "pipeline"
            run_dir = pipeline / ".work" / "run-1"
            candidate = run_dir / "candidate_pypto_wiki"
            candidate.mkdir(parents=True)
            (candidate / "README.md").write_text("new", encoding="utf-8")
            for name in ("mapping.json", "source-map.json", "review.json"):
                (run_dir / name).write_text("{}", encoding="utf-8")
            provenance = pipeline / "provenance"
            with patch.object(workflow, "PYPTO_WIKI", old), patch.object(workflow, "PROVENANCE", provenance):
                result = workflow.publish(run_dir, candidate, {"run_id": "run-1"})
            self.assertEqual((old / "README.md").read_text(encoding="utf-8"), "new")
            self.assertEqual((run_dir / "previous_pypto_wiki" / "README.md").read_text(encoding="utf-8"), "old")
            self.assertTrue((result / "source-map.json").is_file())

    def test_candidate_links_must_resolve_inside_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            candidate = Path(directory) / "candidate"
            topic = candidate / "topics" / "api"
            topic.mkdir(parents=True)
            (candidate / "README.md").write_text("[Index](INDEX.md)", encoding="utf-8")
            (candidate / "INDEX.md").write_text("[API](topics/api/README.md)", encoding="utf-8")
            (topic / "README.md").write_text("Topic", encoding="utf-8")
            validate_candidate(candidate)
            (candidate / "INDEX.md").write_text("[API](../outside.md)", encoding="utf-8")
            with self.assertRaisesRegex(WorkflowError, "Broken or external"):
                validate_candidate(candidate)

    def test_candidate_ignores_link_syntax_inside_fenced_code(self):
        with tempfile.TemporaryDirectory() as directory:
            candidate = Path(directory) / "candidate"
            topic = candidate / "topics" / "api"
            topic.mkdir(parents=True)
            (candidate / "README.md").write_text("Wiki", encoding="utf-8")
            (candidate / "INDEX.md").write_text(
                "`[](const auto& kwargs)`\n\n````cpp\n[](const auto& kwargs)\n````\n",
                encoding="utf-8",
            )
            (topic / "README.md").write_text("Topic", encoding="utf-8")
            validate_candidate(candidate)

    def test_source_map_rejects_paths_outside_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = root / "candidate"
            candidate.mkdir()
            (root / "outside.md").write_text("outside", encoding="utf-8")
            source_map = root / "source-map.json"
            source_map.write_text(json.dumps({
                "schema_version": 1,
                "manifest_sha256": "b" * 64,
                "sources": [{"path": "doc.md", "outputs": ["../outside.md"]}],
            }), encoding="utf-8")
            with self.assertRaisesRegex(WorkflowError, "outside candidate"):
                validate_source_map(
                    source_map,
                    candidate,
                    {"input_files": [{"path": "doc.md"}]},
                    "b" * 64,
                )


if __name__ == "__main__":
    unittest.main()
