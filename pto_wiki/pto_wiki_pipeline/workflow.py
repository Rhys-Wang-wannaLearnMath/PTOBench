#!/usr/bin/env python3
"""Run the offline PTO wiki organization workflow with Pi CLI."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import unquote, urlsplit


PIPELINE = Path(__file__).resolve().parent
PTO_WIKI = PIPELINE.parent
CLEAN_WIKI = PTO_WIKI / "clean_wiki"
PYPTO_WIKI = PTO_WIKI / "pypto_wiki"
MANIFEST = CLEAN_WIKI / "INPUT_MANIFEST.json"
WORK = PIPELINE / ".work"
PROVENANCE = PIPELINE / "provenance"
ENV_FILE = PIPELINE / ".env"
ENV_KEYS = {
    "PTO_WIKI_AGENT",
    "PTO_WIKI_MODEL",
    "PTO_WIKI_REASONING",
    "PTO_WIKI_BASE_URL",
    "PTO_WIKI_API_KEY",
}


class WorkflowError(Exception):
    pass


def read_env(path: Path = ENV_FILE) -> dict[str, str]:
    """Read literal KEY=value lines without shell execution or expansion."""
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise WorkflowError(f"Cannot read {path}; copy .env.example to .env") from error
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if not separator or key not in ENV_KEYS or key in values or "\0" in value:
            raise WorkflowError(f"Invalid or duplicate setting in {path}: {key or '<empty>'}")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    missing = ENV_KEYS - values.keys()
    if missing:
        raise WorkflowError(f"Missing .env settings: {', '.join(sorted(missing))}")
    return values


DEFAULT_PI_BIN = Path("/data1/home/ziruiwang/.local/npm/bin/pi")
PI_READ_ONLY_TOOLS = "read,grep,find,ls"
PI_WRITE_TOOLS = "read,write,edit,grep,find,ls,bash"


def find_pi_binary() -> str | None:
    found = shutil.which("pi")
    if found:
        return found
    if DEFAULT_PI_BIN.is_file() and os.access(DEFAULT_PI_BIN, os.X_OK):
        return str(DEFAULT_PI_BIN)
    return None


def validate_settings(settings: dict[str, str], require_key: bool) -> str:
    expected = {
        "PTO_WIKI_AGENT": "pi",
        "PTO_WIKI_MODEL": "gpt-6-astra",
        "PTO_WIKI_REASONING": "high",
    }
    for key, value in expected.items():
        if settings[key] != value:
            raise WorkflowError(f"{key} must be {value!r}")
    parsed = urlsplit(settings["PTO_WIKI_BASE_URL"])
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
        raise WorkflowError("PTO_WIKI_BASE_URL must be a valid HTTP(S) URL without embedded credentials")
    pi_bin = find_pi_binary()
    if not pi_bin:
        raise WorkflowError("Pi CLI was not found on PATH or at default npm bin")
    if require_key and not settings["PTO_WIKI_API_KEY"].strip():
        raise WorkflowError("Fill PTO_WIKI_API_KEY in pto_wiki_pipeline/.env before running")
    return pi_bin


def validate_manifest(manifest_path: Path = MANIFEST, clean_root: Path = CLEAN_WIKI) -> tuple[dict, str]:
    try:
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
    except (OSError, json.JSONDecodeError) as error:
        raise WorkflowError(f"Cannot read input manifest: {error}") from error
    files = manifest.get("input_files")
    if not isinstance(files, list) or not files:
        raise WorkflowError("Input manifest has no input_files list")
    clean_root = clean_root.resolve()
    seen: set[str] = set()
    for item in files:
        if not isinstance(item, dict):
            raise WorkflowError("Input manifest contains an invalid file entry")
        relative = item.get("path")
        if not isinstance(relative, str) or relative in seen:
            raise WorkflowError(f"Invalid or duplicate input path: {relative!r}")
        seen.add(relative)
        source = clean_root / relative
        try:
            resolved = source.resolve(strict=True)
            if not resolved.is_relative_to(clean_root) or not resolved.is_file():
                raise WorkflowError(f"Input path escapes clean_wiki or is not a file: {relative}")
            content = resolved.read_bytes()
        except OSError as error:
            raise WorkflowError(f"Missing manifest input {relative}: {error}") from error
        digest = hashlib.sha256(content).hexdigest()
        if len(content) != item.get("bytes") or digest != item.get("sha256"):
            raise WorkflowError(f"Input differs from manifest: {relative}")
    return manifest, hashlib.sha256(raw).hexdigest()


def load_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise WorkflowError(f"Expected valid JSON at {path}: {error}") from error
    if not isinstance(data, dict):
        raise WorkflowError(f"Expected a JSON object at {path}")
    return data


def validate_mapping(path: Path, manifest: dict, manifest_hash: str) -> None:
    data = load_json(path)
    if data.get("schema_version") != 1 or data.get("manifest_sha256") != manifest_hash:
        raise WorkflowError("Mapping schema or input manifest hash is incorrect")
    expected = {item["path"] for item in manifest["input_files"]}
    found: set[str] = set()
    topic_ids: set[str] = set()
    topics = data.get("topics")
    if not isinstance(topics, list) or not topics:
        raise WorkflowError("Mapping has no topics")
    for topic in topics:
        if not isinstance(topic, dict) or not isinstance(topic.get("id"), str) or not re.fullmatch(
            r"[a-z0-9]+(?:-[a-z0-9]+)*", topic["id"]
        ):
            raise WorkflowError("Mapping contains an invalid topic")
        if topic["id"] in topic_ids:
            raise WorkflowError(f"Duplicate topic id: {topic['id']}")
        topic_ids.add(topic["id"])
        sources = topic.get("sources")
        if not isinstance(sources, list) or any(not isinstance(source, str) for source in sources):
            raise WorkflowError(f"Topic {topic['id']} has no source list")
        found.update(sources)
    unknown = sorted(found - expected)
    missing = sorted(expected - found)
    if unknown or missing:
        detail = []
        if missing:
            detail.append(f"missing={missing[:10]}")
        if unknown:
            detail.append(f"unknown={unknown[:10]}")
        raise WorkflowError(
            f"Mapping coverage mismatch: {len(missing)} missing, {len(unknown)} unknown ({'; '.join(detail)})"
        )


def validate_source_map(path: Path, candidate: Path, manifest: dict, manifest_hash: str) -> None:
    data = load_json(path)
    if data.get("schema_version") != 1 or data.get("manifest_sha256") != manifest_hash:
        raise WorkflowError("Source map schema or input manifest hash is incorrect")
    expected = {item["path"] for item in manifest["input_files"]}
    sources = data.get("sources")
    if not isinstance(sources, list):
        raise WorkflowError("Source map has no sources list")
    found: set[str] = set()
    for item in sources:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise WorkflowError("Source map contains an invalid source entry")
        source = item["path"]
        if source in found:
            raise WorkflowError(f"Duplicate source map entry: {source}")
        found.add(source)
        outputs = item.get("outputs")
        if not isinstance(outputs, list) or not outputs or any(not isinstance(output, str) for output in outputs):
            raise WorkflowError(f"Source has no output mapping: {source}")
        for output in outputs:
            if Path(output).is_absolute():
                raise WorkflowError(f"Invalid output path for {source}")
            target = (candidate / output).resolve()
            if not target.is_relative_to(candidate.resolve()) or not target.is_file():
                raise WorkflowError(f"Mapped output is missing or outside candidate: {output}")
    if found != expected:
        raise WorkflowError(f"Source map coverage mismatch: {len(expected - found)} missing, {len(found - expected)} unknown")


def validate_candidate(candidate: Path) -> None:
    for path in candidate.rglob("*"):
        if path.is_symlink():
            raise WorkflowError(f"Candidate contains a symbolic link: {path.relative_to(candidate)}")
    if not (candidate / "README.md").is_file() or not (candidate / "INDEX.md").is_file():
        raise WorkflowError("Candidate must contain README.md and INDEX.md")
    topics = candidate / "topics"
    if not topics.is_dir() or not any(topics.rglob("*.md")):
        raise WorkflowError("Candidate has no topic documents")
    link_pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for markdown in candidate.rglob("*.md"):
        try:
            text = markdown.read_text(encoding="utf-8")
        except UnicodeError as error:
            raise WorkflowError(f"Candidate Markdown is not UTF-8: {markdown.relative_to(candidate)}") from error
        visible_lines = []
        fence_char = None
        fence_length = 0
        for line in text.splitlines():
            fence = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
            if fence_char is None:
                if fence:
                    fence_char = fence.group(1)[0]
                    fence_length = len(fence.group(1))
                    visible_lines.append("")
                else:
                    visible_lines.append(line)
                continue
            visible_lines.append("")
            if re.fullmatch(rf" {{0,3}}{re.escape(fence_char)}{{{fence_length},}}[ \t]*", line):
                fence_char = None
                fence_length = 0
        text = re.sub(r"(`+).*?\1", "", "\n".join(visible_lines), flags=re.DOTALL)
        for raw_target in link_pattern.findall(text):
            target = raw_target.strip().split(maxsplit=1)[0].strip("<>")
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            if "clean_wiki" in target:
                raise WorkflowError(f"Candidate links back to clean_wiki: {markdown.relative_to(candidate)}")
            target_path = unquote(target.split("#", 1)[0])
            resolved = (markdown.parent / target_path).resolve()
            if not resolved.is_relative_to(candidate.resolve()) or not resolved.exists():
                raise WorkflowError(f"Broken or external candidate link in {markdown.relative_to(candidate)}: {target}")


def render_prompt(name: str, **values: str) -> str:
    prompt = (PIPELINE / "prompts" / name).read_text(encoding="utf-8")
    for key, value in values.items():
        prompt = prompt.replace("{{" + key + "}}", value)
    return prompt


def extract_json_object(text: str) -> dict:
    stripped = text.strip()
    fence_match = re.search(r"```(?:json)?\s*\n(.*?)\n```", stripped, flags=re.DOTALL | re.IGNORECASE)
    candidates = [stripped]
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(stripped[first_brace : last_brace + 1])
    for candidate_text in candidates:
        try:
            parsed = json.loads(candidate_text)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise WorkflowError("Expected a valid JSON object in Pi output")


def tree_hash(root: Path) -> str:
    hasher = hashlib.sha256()
    root = root.resolve()
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        if path.is_file() and not path.is_symlink():
            hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def materialize_pi_config(run_dir: Path, settings: dict[str, str]) -> Path:
    config_dir = run_dir / "pi-config"
    config_dir.mkdir(parents=True, exist_ok=True)
    pi_settings = {
        "defaultProvider": "pto_wiki",
        "defaultModel": settings["PTO_WIKI_MODEL"],
        "defaultThinkingLevel": settings["PTO_WIKI_REASONING"],
    }
    pi_models = {
        "providers": {
            "pto_wiki": {
                "baseUrl": settings["PTO_WIKI_BASE_URL"],
                "api": "openai-responses",
                "apiKey": "$PTO_WIKI_API_KEY",
                "models": [
                    {
                        "id": settings["PTO_WIKI_MODEL"],
                        "input": ["text"],
                        "reasoning": True,
                        "contextWindow": 400000,
                        "compat": {"supportsMaxOutputTokens": False},
                    }
                ],
            }
        }
    }
    (config_dir / "settings.json").write_text(json.dumps(pi_settings, indent=2) + "\n", encoding="utf-8")
    (config_dir / "models.json").write_text(json.dumps(pi_models, indent=2) + "\n", encoding="utf-8")
    return config_dir


def materialize_write_guard(run_dir: Path, candidate: Path, clean_wiki: Path = CLEAN_WIKI) -> Path:
    guard = run_dir / "pi-write-guard.mjs"
    candidate_real = str(candidate.resolve())
    clean_real = str(clean_wiki.resolve())
    guard.write_text(
        f"""import fs from 'node:fs';
import path from 'node:path';

const writeTools = new Set(['write', 'edit']);
const allowedRoot = {json.dumps(candidate_real)};
const forbiddenRoot = {json.dumps(clean_real)};

function within(target, root) {{
  const rel = path.relative(root, target);
  return rel === '' || (!rel.startsWith(`..${{path.sep}}`) && rel !== '..' && !path.isAbsolute(rel));
}}

function canonical(target) {{
  let cur = path.resolve(target);
  const suffix = [];
  while (!fs.existsSync(cur)) {{
    const parent = path.dirname(cur);
    if (parent === cur) return path.resolve(target);
    suffix.unshift(path.basename(cur));
    cur = parent;
  }}
  try {{
    return path.resolve(fs.realpathSync(cur), ...suffix);
  }} catch {{
    return path.resolve(target);
  }}
}}

export default function (pi) {{
  pi.on('tool_call', (event, context) => {{
    if (!writeTools.has(event.toolName)) return undefined;
    const rawPath = event.input && typeof event.input.path === 'string' ? event.input.path : '';
    if (!rawPath) return {{ block: true, reason: 'Missing target path for write tool' }};
    const cwd = context.cwd || process.cwd();
    const real = canonical(path.resolve(cwd, rawPath));
    if (within(real, forbiddenRoot) || !within(real, allowedRoot)) {{
      return {{ block: true, reason: `Writes are restricted strictly inside ${{allowedRoot}}` }};
    }}
    return undefined;
  }});
}}
""",
        encoding="utf-8",
    )
    return guard


def pi_command(
    pi_bin: str,
    settings: dict[str, str],
    session_dir: Path,
    mode: str,
    prompt: str,
    *,
    write_guard: Path | None = None,
) -> list[str]:
    tools = PI_READ_ONLY_TOOLS if mode == "read-only" else PI_WRITE_TOOLS
    cmd = [
        pi_bin,
        "--print",
        "--provider", "pto_wiki",
        "--model", settings["PTO_WIKI_MODEL"],
        "--thinking", settings["PTO_WIKI_REASONING"],
        "--tools", tools,
        "--no-extensions",
        "--no-mcp",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--no-approve",
        "--session-dir", str(session_dir),
    ]
    if mode != "read-only" and write_guard is not None:
        cmd.extend(["--extension", str(write_guard)])
    cmd.extend(["--", prompt])
    return cmd


def _env_with_no_proxy(base_url: str, pi_config_dir: Path, settings: dict[str, str]) -> dict[str, str]:
    child_env = os.environ.copy()
    child_env["PI_CODING_AGENT_DIR"] = str(pi_config_dir)
    child_env["PI_OFFLINE"] = "1"
    child_env["PTO_WIKI_API_KEY"] = settings["PTO_WIKI_API_KEY"]
    host = urlsplit(base_url).hostname
    if host:
        for var in ("NO_PROXY", "no_proxy"):
            existing = [item.strip() for item in child_env.get(var, "").split(",") if item.strip()]
            if host not in existing:
                existing.append(host)
            child_env[var] = ",".join(existing)
    return child_env


def run_pi(
    pi_bin: str,
    cwd: Path,
    mode: str,
    settings: dict[str, str],
    run_dir: Path,
    stage_name: str,
    output: Path,
    prompt: str,
    *,
    expect_json: bool = False,
    write_guard: Path | None = None,
) -> None:
    pi_config_dir = materialize_pi_config(run_dir, settings)
    session_dir = run_dir / "pi-sessions" / stage_name
    session_dir.mkdir(parents=True, exist_ok=True)
    cmd = pi_command(pi_bin, settings, session_dir, mode, prompt, write_guard=write_guard)
    result = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        env=_env_with_no_proxy(settings["PTO_WIKI_BASE_URL"], pi_config_dir, settings),
        check=False,
    )
    if result.stderr:
        (run_dir / f"{stage_name}.stderr.log").write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        tail = (result.stderr or result.stdout or "").strip()[-400:]
        raise WorkflowError(f"Pi exited with status {result.returncode} in {stage_name}: {tail}")
    stdout = (result.stdout or "").strip()
    if not stdout:
        raise WorkflowError(f"Pi produced empty output in {stage_name}; work files are retained")
    if expect_json:
        parsed = extract_json_object(stdout)
        output.write_text(json.dumps(parsed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        output.write_text(stdout + "\n", encoding="utf-8")


def publish(run_dir: Path, candidate: Path, run_metadata: dict) -> Path:
    if not candidate.is_dir() or not PYPTO_WIKI.is_dir():
        raise WorkflowError("Candidate and current pypto_wiki must both be directories")
    provenance_dir = PROVENANCE / run_dir.name
    provenance_dir.mkdir(parents=True, exist_ok=False)
    run_metadata["review_status"] = "pass"
    for name in ("mapping.json", "source-map.json", "review.json"):
        shutil.copy2(run_dir / name, provenance_dir / name)
    metadata_path = run_dir / "run.json"
    metadata_path.write_text(json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(metadata_path, provenance_dir / "run.json")

    backup = run_dir / "previous_pypto_wiki"
    if PYPTO_WIKI.exists():
        if backup.exists():
            raise WorkflowError(f"Backup path already exists: {backup}")
        os.replace(PYPTO_WIKI, backup)
    try:
        os.replace(candidate, PYPTO_WIKI)
    except OSError:
        if backup.exists() and not PYPTO_WIKI.exists():
            os.replace(backup, PYPTO_WIKI)
        raise
    return provenance_dir


def check() -> int:
    settings = read_env()
    pi_bin = validate_settings(settings, require_key=False)
    manifest, digest = validate_manifest()
    print(f"Input manifest: valid ({len(manifest['input_files'])} files, sha256 {digest})")
    print(f"Pi CLI: {pi_bin}")
    print(f"Model: {settings['PTO_WIKI_MODEL']} / reasoning {settings['PTO_WIKI_REASONING']} (openai-responses)")
    print(f"Base URL: {settings['PTO_WIKI_BASE_URL']}")
    print(f"API key: {'configured' if settings['PTO_WIKI_API_KEY'].strip() else 'empty; fill .env before run'}")
    return 0


def run(resume_run_id: str | None = None) -> int:
    settings = read_env()
    pi_bin = validate_settings(settings, require_key=True)
    manifest, manifest_hash = validate_manifest()
    if resume_run_id:
        run_id = resume_run_id
        run_dir = WORK / run_id
        if not run_dir.is_dir():
            raise WorkflowError(f"Resume run directory does not exist: {run_dir}")
        candidate = run_dir / "candidate_pypto_wiki"
        candidate.mkdir(parents=True, exist_ok=True)
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_dir = WORK / run_id
        candidate = run_dir / "candidate_pypto_wiki"
        candidate.mkdir(parents=True)
    write_guard = materialize_write_guard(run_dir, candidate, CLEAN_WIKI)
    metadata = {
        "schema_version": 1,
        "run_id": run_id,
        "manifest_sha256": manifest_hash,
        "input_count": len(manifest["input_files"]),
        "agent": settings["PTO_WIKI_AGENT"],
        "model": settings["PTO_WIKI_MODEL"],
        "reasoning": settings["PTO_WIKI_REASONING"],
        "base_url": settings["PTO_WIKI_BASE_URL"],
    }
    (run_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    common = {"CLEAN_WIKI": str(CLEAN_WIKI), "MANIFEST_SHA256": manifest_hash}
    mapping_path = run_dir / "mapping.json"
    if resume_run_id and mapping_path.is_file():
        validate_mapping(mapping_path, manifest, manifest_hash)
        print(f"[1/3] Reusing validated mapping from {run_id}", flush=True)
    else:
        print("[1/3] Mapping source documents", flush=True)
        map_prompt = render_prompt("01-map.md", **common)
        for map_attempt in range(1, 3):
            stage_name = "01-map" if map_attempt == 1 else f"01-map-retry-{map_attempt - 1}"
            run_pi(
                pi_bin, run_dir, "read-only", settings, run_dir, stage_name,
                mapping_path,
                map_prompt,
                expect_json=True,
            )
            validate_manifest()
            try:
                validate_mapping(mapping_path, manifest, manifest_hash)
                break
            except WorkflowError as error:
                if map_attempt == 2:
                    raise
                print(f"[1/3] Retrying mapping after validation error: {error}", flush=True)
                map_prompt = (
                    render_prompt("01-map.md", **common)
                    + f"\n\nYour previous draft at {mapping_path} failed validation: {error}\n"
                    + "Read that draft, fix ONLY the validation issue so every manifest file is covered exactly, "
                    + "and return the complete corrected JSON object.\n"
                )

    print("[2/3] Organizing pypto_wiki", flush=True)
    source_map = candidate / "source-map.json"
    org_feedback = ""
    if resume_run_id and source_map.is_file():
        try:
            validate_source_map(source_map, candidate, manifest, manifest_hash)
            validate_candidate(candidate)
            print(f"[2/3] Reusing validated candidate from {run_id}", flush=True)
            need_organize = False
        except WorkflowError as error:
            print(f"[2/3] Repairing resumed candidate after validation error: {error}", flush=True)
            org_feedback = f"Fix this local validation error in {candidate}: {error}"
            need_organize = True
    else:
        need_organize = True

    if need_organize:
        for org_attempt in range(1, 3):
            stage_name = "02-organize" if org_attempt == 1 and not org_feedback else f"02-organize-fix-{org_attempt}"
            run_pi(
                pi_bin, candidate, "workspace-write", settings, run_dir, stage_name,
                run_dir / f"{stage_name}.md",
                render_prompt(
                    "02-organize.md",
                    **common,
                    MAPPING=str(mapping_path),
                    CANDIDATE=str(candidate),
                    REVIEW_FEEDBACK=org_feedback,
                ),
                write_guard=write_guard,
            )
            validate_manifest()
            try:
                validate_source_map(source_map, candidate, manifest, manifest_hash)
                validate_candidate(candidate)
                break
            except WorkflowError as error:
                if org_attempt == 2:
                    raise
                print(f"[2/3] Retrying organize after validation error: {error}", flush=True)
                org_feedback = f"Fix ALL local validation errors in {candidate} (first error: {error}). Check every internal Markdown link in {candidate} resolves inside {candidate}."

    print("[3/3] Independent review", flush=True)
    passed = False
    feedback = ""
    for review_number in range(1, 4):
        review_path = run_dir / f"review-{review_number}.json"
        before_candidate_hash = tree_hash(candidate)
        run_pi(
            pi_bin, run_dir, "read-only", settings, run_dir, f"03-review-{review_number}",
            review_path,
            render_prompt(
                "03-review.md",
                CLEAN_WIKI=str(CLEAN_WIKI),
                CANDIDATE=str(candidate),
                MAPPING=str(run_dir / "mapping.json"),
                SOURCE_MAP=str(source_map),
            ),
            expect_json=True,
        )
        validate_manifest()
        if tree_hash(candidate) != before_candidate_hash:
            raise WorkflowError(f"Read-only review {review_number} modified candidate directory")
        review = load_json(review_path)
        if not isinstance(review.get("findings"), list):
            raise WorkflowError(f"Invalid review response; see {review_path}")
        if review.get("status") == "pass" and not review["findings"]:
            shutil.copy2(review_path, run_dir / "review.json")
            passed = True
            break
        if review.get("status") != "revise" or not review["findings"]:
            raise WorkflowError(f"Invalid or incomplete review; see {review_path}")
        feedback = json.dumps(review["findings"], ensure_ascii=False, indent=2)
        if review_number < 3:
            run_pi(
                pi_bin, candidate, "workspace-write", settings, run_dir,
                f"02-organize-rev-{review_number}",
                run_dir / f"organize-revision-{review_number}.md",
                render_prompt(
                    "02-organize.md",
                    **common,
                    MAPPING=str(run_dir / "mapping.json"),
                    CANDIDATE=str(candidate),
                    REVIEW_FEEDBACK=feedback,
                ),
                write_guard=write_guard,
            )
            validate_manifest()
            validate_source_map(source_map, candidate, manifest, manifest_hash)
            validate_candidate(candidate)
    if not passed:
        raise WorkflowError(f"Review still requires revision after two attempts; see {run_dir}")

    validate_manifest()
    shutil.copy2(source_map, run_dir / "source-map.json")
    source_map.unlink()
    provenance_dir = publish(run_dir, candidate, metadata)
    print(f"Published pypto_wiki: {PYPTO_WIKI}")
    print(f"Review and source records: {provenance_dir}")
    print(f"Previous pypto_wiki backup: {run_dir / 'previous_pypto_wiki'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run"))
    parser.add_argument("--resume", default=None, help="Resume an existing .work/<run-id> directory")
    args = parser.parse_args()
    try:
        return check() if args.command == "check" else run(resume_run_id=args.resume)
    except WorkflowError as error:
        print(f"Workflow error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
