"""Short-lived, separately archived Pi sessions for PTOmni roles."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import uuid
from typing import Any

from modes._shared import config, provider, recording

from .contracts import EventRef, ROLES, TUNERS, RoleOutput, WorkspaceRef
from .prompts import role_prompt
from .tools import (AnalyzerToolAdapter, CombinedAnalyzerToolAdapter, RefreshingAnalyzerToolAdapter,
                    WikiToolAdapter,
                    WIKI_SEARCH_SPEC, tool_names_by_role, tool_server_type, verify_source_identity)
from .profile_reader import ProfileReaderToolAdapter, PROFILE_READ_SPEC


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluator"))
import agent_launch
import file_tree
import isolation


class RoleSession:
    def __init__(self, profile: dict[str, Any], session_root: str | Path,
                 archive_root: str | Path, *, timeout: float = 3600):
        if profile.get("backend") != "pi":
            raise ValueError("PTOmni RoleSession supports Pi only")
        if type(timeout) not in (int, float) or timeout <= 0:
            raise ValueError("RoleSession timeout must be positive")
        self.profile = profile
        self.session_root = Path(session_root).resolve(strict=True)
        self.archive_root = Path(archive_root).resolve()
        try:
            self.archive_root.relative_to(self.session_root / "method/ptomni")
        except ValueError as error:
            raise ValueError("RoleSession archive must stay inside method/ptomni") from error
        self.archive_root.mkdir(parents=True, exist_ok=True)
        self.timeout = float(timeout)
        self.session = json.loads((self.session_root / "session.json").read_text(encoding="utf-8"))
        if (not isinstance(self.session, dict) or not self.session.get("session_id")
                or not self.session.get("case_id")):
            raise ValueError("Session metadata has no valid identity")
        self._extension = Path(__file__).with_name("bridge") / "pi_analyzer.ts"
        self._agent_extension = self.session_root / "agent/pi-tools/ptomni_analyzer.ts"
        self._agent_specs = self._agent_extension.with_name("pto-analyzer-specs.json")
        verify_source_identity()
        if profile.get("mode_provider"):
            self.profile = provider.prepare(profile, self.session_root, gateway=isolation.enabled())

    def invoke(self, role: str, task_context: Any, workspace: WorkspaceRef | dict[str, Any] | None = None,
               tool_scope: tuple[str, ...] | list[str] | None = None,
               *, tool_session: Any = None,
               profile_event: EventRef | dict[str, Any] | None = None,
               profile_reader: Any = None,
               wiki_reader: Any = None,
               dossier_path: str | Path | None = None,
               correction: str | None = None) -> RoleOutput:
        if role not in ROLES:
            raise ValueError(f"unsupported PTOmni role: {role}")
        workspace_ref, cwd, temporary = self._workspace(role, workspace,
                                                        dossier_only=dossier_path is not None)
        dossier_mount = None
        task_context_path = None
        task_context_file = None
        context_archive_path = None
        prompt_context = task_context
        try:
            round_id = self._round_id(task_context)
            if workspace_ref is not None and workspace_ref.round_id != round_id:
                raise ValueError("role workspace Round does not match task context")
            task_context_file = f"./.ptomni_task_context_{uuid.uuid4().hex}.json"
            prompt_context = {"round_id": round_id, "task_context_file": task_context_file}
            if dossier_path is not None:
                if role != "Assembler":
                    raise ValueError("only Assembler can receive a Candidate dossier")
                dossier_mount = self._stage_dossier(cwd, dossier_path)
            selected_profile = self._validate_profile_binding(tool_session, profile_event)
            adapter = self._tool_adapter(
                role, tool_scope, tool_session, profile_reader, wiki_reader,
                session_root=self.session_root,
                workspace_id=workspace_ref.workspace_id if workspace_ref is not None else None,
            )
            role_prompt(role, prompt_context)
        except Exception:
            if dossier_mount is not None:
                self._remove_dossier(dossier_mount)
            if temporary:
                shutil.rmtree(cwd, ignore_errors=True)
            raise
        role_directory = {"Compute": "tuner_compute", "Dataflow": "tuner_dataflow",
                          "Schedule": "tuner_schedule"}.get(role, role.lower())
        round_root = self.archive_root / f"round_{round_id:03d}" / role_directory
        invocation = round_root / f"invocation_{uuid.uuid4().hex}"
        try:
            invocation.mkdir(parents=True, exist_ok=False)
        except Exception:
            if dossier_mount is not None:
                self._remove_dossier(dossier_mount)
            if temporary:
                shutil.rmtree(cwd, ignore_errors=True)
            raise
        attempts: list[dict[str, Any]] = []
        correction_text = correction
        try:
            context_archive_path = invocation / "task_context.json"
            _write_json(context_archive_path, task_context)
            task_context_path = cwd / task_context_file
            _write_text(task_context_path, context_archive_path.read_text())
            for attempt_number in (1, 2):
                attempt = invocation / f"attempt_{attempt_number:02d}"
                attempt.mkdir()
                prompt = role_prompt(role, prompt_context, correction=correction_text)
                _write_text(attempt / "prompt.txt", prompt)
                result = self._run_attempt(role, cwd, attempt, prompt, adapter, selected_profile)
                parsed = self._handoff(result["stdout"])
                result["structured_output"] = parsed
                result["handoff.json"] = {
                    "role": role, "status": result["status"], "structured_output": parsed,
                    "parse_error": "handoff is not a JSON object" if parsed is None else None,
                }
                _write_json(attempt / "handoff.json", result["handoff.json"])
                attempts.append(result)
                if result["status"] != "completed":
                    break
                if parsed is not None:
                    break
                if attempt_number == 1:
                    previous = self._last_assistant_text(result["stdout"])[-8000:]
                    correction_text = (
                        "Return only one valid JSON object, without Markdown fences. Do not edit the Candidate, "
                        "run commands, or call tools; only report completed work. Previous response:\n" + previous)

            final = attempts[-1]
            if final["status"] == "completed" and final["structured_output"] is None:
                final_status = "incomplete"
            else:
                final_status = final["status"]
            handoff = {
                "schema_version": 1, "role": role, "status": final_status,
                "structured_output": final["structured_output"],
                "attempts": [str(Path(item["attempt_path"]).relative_to(self.archive_root))
                             for item in attempts],
            }
            _write_json(invocation / "handoff.json", handoff)
            stdout = "\n".join(item["stdout"] for item in attempts)
            stderr = "\n".join(item["stderr"] for item in attempts)
            return RoleOutput.from_dict({
                "role": role, "status": final_status, "structured_output": final["structured_output"],
                "stdout": stdout, "stderr": stderr,
                "session_ref": str(invocation.relative_to(self.archive_root)),
            })
        finally:
            if task_context_path is not None:
                task_context_path.unlink(missing_ok=True)
            if dossier_mount is not None:
                self._remove_dossier(dossier_mount)
            if temporary:
                shutil.rmtree(cwd, ignore_errors=True)

    def _workspace(self, role: str, value: WorkspaceRef | dict[str, Any] | None,
                   *, dossier_only: bool = False):
        if role in TUNERS or role == "Assembler" and value is not None:
            if value is None:
                raise ValueError(f"{role} requires its assigned Candidate workspace")
            ref = WorkspaceRef.from_dict(value.to_dict() if isinstance(value, WorkspaceRef) else value)
            expected_owner = role if role in TUNERS else "Assembler"
            if ref.owner != expected_owner:
                raise ValueError(f"{role} must use its own assigned workspace")
            self._validate_workspace_ref(ref)
            workspaces = self.session_root / "workspaces"
            if workspaces.is_symlink() or not workspaces.is_dir():
                raise ValueError("Session workspaces directory is unavailable")
            path = self.session_root / "workspaces" / ref.workspace_id
            if path.is_symlink() or not path.is_dir():
                raise ValueError("role workspace is not a real directory in this Session")
            return ref, path, False
        if role == "Assembler" and value is None and not dossier_only:
            raise ValueError("Assembler without a Candidate workspace requires its dossier")
        if value is not None:
            raise ValueError(f"{role} does not use a Candidate workspace")
        workspaces = self.session_root / "workspaces"
        if workspaces.is_symlink() or not workspaces.is_dir():
            raise ValueError("Session workspaces directory is unavailable")
        # Keep role scratch outside candidate/ and below a registered root.
        # Fork recovery requires every direct entry in workspaces/ to be registered.
        seed = workspaces / "worker_000"
        if seed.is_symlink() or not seed.is_dir():
            raise ValueError("Session seed workspace is unavailable")
        cwd = seed / f".ptomni_{role.lower()}_{uuid.uuid4().hex}"
        cwd.mkdir(mode=0o770)
        return None, cwd, True

    def _stage_dossier(self, cwd: Path, value: str | Path) -> Path:
        try:
            source_input = Path(value)
            if not source_input.is_absolute():
                source_input = self.archive_root / source_input
            source_path = Path(os.path.abspath(source_input))
            relative = source_path.relative_to(self.archive_root)
            current = self.archive_root
            for part in relative.parts:
                current = current / part
                if current.is_symlink():
                    raise ValueError("Assembler dossier cannot contain a symlink path")
            source = source_path.resolve(strict=True)
            source.relative_to(self.archive_root)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            raise ValueError("Assembler dossier must be an archived Session-local directory") from error
        if (not source.is_dir() or (source / "dossier.json").is_symlink()
                or not (source / "dossier.json").is_file()):
            raise ValueError("Assembler dossier is not a directory")
        for current, directories, files in os.walk(source, followlinks=False):
            current_path = Path(current)
            if current_path.is_symlink() or any((current_path / item).is_symlink()
                                                for item in (*directories, *files)):
                raise ValueError("Assembler dossier contains a symlink")
        target = cwd / ".ptomni_dossier"
        if target.exists() or target.is_symlink():
            raise ValueError("Assembler dossier mount already exists")
        shutil.copytree(source, target)
        for current, directories, files in os.walk(target, topdown=False):
            directory = Path(current)
            for name in files:
                (directory / name).chmod(0o444)
            for name in directories:
                (directory / name).chmod(0o555)
            directory.chmod(0o555)
        return target

    @staticmethod
    def _remove_dossier(path: Path) -> None:
        if path.is_symlink():
            path.unlink(missing_ok=True)
            return
        if not path.exists():
            return
        for current, directories, files in os.walk(path, topdown=False, followlinks=False):
            directory = Path(current)
            for name in files:
                item = directory / name
                if item.is_symlink():
                    item.unlink(missing_ok=True)
                    continue
                try:
                    item.chmod(0o600)
                except OSError:
                    pass
            for name in directories:
                item = directory / name
                if item.is_symlink():
                    item.unlink(missing_ok=True)
                    continue
                try:
                    item.chmod(0o700)
                except OSError:
                    pass
            try:
                directory.chmod(0o700)
            except OSError:
                pass
        shutil.rmtree(path, ignore_errors=True)

    def _validate_workspace_ref(self, ref: WorkspaceRef) -> None:
        if (ref.session_id != self.session.get("session_id")
                or ref.case_id != self.session.get("case_id")):
            raise ValueError("role workspace Session or Case does not match")
        if Path(ref.workspace_id).name != ref.workspace_id or ref.workspace_id.startswith("."):
            raise ValueError("role workspace identity is invalid")

    @staticmethod
    def _round_id(context: Any) -> int:
        value = context.get("round_id", 0) if isinstance(context, dict) else 0
        if type(value) is not int or value < 0:
            raise ValueError("task context round_id must be a nonnegative integer")
        return value

    @staticmethod
    def _validate_profile_binding(tool_session: Any, event: EventRef | dict[str, Any] | None) -> EventRef | None:
        if event is None and tool_session is not None:
            raise ValueError("Analyzer ToolSession requires the Host-selected Profile Event")
        if event is None:
            return None
        ref = EventRef.from_dict(event.to_dict() if isinstance(event, EventRef) else event)
        if ref.action != "profile" or ref.mode != "combined" or ref.state != "completed" or not ref.integrity_passed:
            raise ValueError("Analyzer ToolSession requires a completed, intact combined Profile Event")
        if tool_session is None:
            return ref
        identity = {"session_id": ref.session_id, "event_seq": ref.event_seq, "event_id": ref.event_id,
                    "case_id": ref.case_id, "candidate_sha256": ref.candidate_sha256, "mode": ref.mode}
        sessions = tool_session if isinstance(tool_session, (list, tuple)) else (tool_session,)
        for selected in sessions:
            if getattr(selected, "profile", None) != identity:
                raise ValueError("Analyzer ToolSession Profile identity does not match the Host-selected Event")
        return ref

    @staticmethod
    def _tool_adapter(role: str, scope: tuple[str, ...] | list[str] | None, tool_session: Any,
                      profile_reader: Any = None, wiki_reader: Any = None,
                      *, session_root: Path | None = None, workspace_id: str | None = None):
        if scope is None and tool_session is not None:
            raise ValueError("tool_session requires an explicit tool_scope")
        if scope is None:
            names = ()
        else:
            names = (scope,) if isinstance(scope, str) else tuple(scope)
        if profile_reader is not None:
            reader_names = {spec["name"] for spec in profile_reader.specifications()}
            if reader_names != {PROFILE_READ_SPEC["name"]}:
                raise ValueError("Profile Reader tool scope is not the frozen read tool")
            names = (*names, PROFILE_READ_SPEC["name"])
        if wiki_reader is not None:
            wiki_names = {spec["name"] for spec in WikiToolAdapter(wiki_reader).specifications()}
            if wiki_names != {WIKI_SEARCH_SPEC["name"]}:
                raise ValueError("Wiki tool scope is not the frozen read tool")
            names = (*names, WIKI_SEARCH_SPEC["name"])
        if not names and tool_session is None and profile_reader is None and wiki_reader is None:
            return None
        if not names or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
            raise ValueError("tool_scope must contain unique tool names")
        if role not in TUNERS and role != "Assembler" and tool_session is not None:
            raise ValueError(f"{role} cannot receive Analyzer tools in this task")
        roles = (role,) if role in TUNERS else TUNERS if role == "Assembler" else ()
        allowed = {name for tuner in roles for name in tool_names_by_role()[tuner]}
        allowed.add(PROFILE_READ_SPEC["name"])
        allowed.add(WIKI_SEARCH_SPEC["name"])
        if set(names) - allowed:
            raise ValueError("tool_scope exceeds the role's Analyzer permissions")
        if tool_session is None and profile_reader is None and wiki_reader is None:
            raise ValueError("tool_scope requires a Profile-bound Analyzer ToolSession")
        adapters = []
        if tool_session is not None:
            if role == "Assembler" and isinstance(tool_session, (list, tuple)):
                adapters.append(CombinedAnalyzerToolAdapter(tool_session))
            elif role in TUNERS and session_root is not None and workspace_id is not None:
                adapters.append(RefreshingAnalyzerToolAdapter(tool_session, session_root, workspace_id))
            else:
                adapters.append(AnalyzerToolAdapter(tool_session))
        if profile_reader is not None:
            adapters.append(profile_reader)
        if wiki_reader is not None:
            adapters.append(WikiToolAdapter(wiki_reader))
        adapter = adapters[0] if len(adapters) == 1 else _ToolBundle(adapters)
        specifications = adapter.specifications()
        by_name = {item["name"]: item for item in specifications}
        if set(names) - by_name.keys():
            raise ValueError("tool_scope is not available in the supplied ToolSession")
        return _ScopedAdapter(adapter, names)

    def _run_attempt(self, role: str, cwd: Path, attempt: Path, prompt: str, adapter: Any,
                     profile_event: EventRef | None):
        try:
            before_native = self._native_snapshot()
        except Exception as error:
            return self._save_failed_attempt(
                role, cwd, attempt, {}, f"{type(error).__name__}: {error}")
        call_log = attempt / "analyzer_calls"
        socket_path = self.session_root / "agent" / f"ptomni_{uuid.uuid4().hex}.sock"
        server = None
        process = None
        environment: dict[str, str] = {}
        status = "failed"
        error_text = ""
        if adapter is not None:
            try:
                specifications = adapter.specifications()
                self._archive_extension(attempt, specifications)
                self._install_extension(specifications)
                server = tool_server_type()(adapter, socket_path, call_log)
            except Exception as error:
                error_text = f"{type(error).__name__}: {error}"
                return self._save_failed_attempt(role, cwd, attempt, before_native, error_text)

        stdout_path, stderr_path = attempt / "stdout.log", attempt / "stderr.log"
        stdout_path.touch()
        stderr_path.touch()
        previous_handlers = {}
        try:
            if threading_is_main_thread():
                for signum in (signal.SIGTERM, signal.SIGINT):
                    previous_handlers[signum] = signal.signal(signum, _raise_interrupted)
            argv, additions = config.render(self.profile, cwd, self.session_root, prompt)
            environment = {**os.environ, **self.profile.get("env", {}), **additions,
                           **provider.credentials(self.profile)}
            if adapter is None:
                environment.pop("PTOBENCH_PI_TOOL_SOCKET", None)
            recorded_argv = list(argv)
            prompt_index = recorded_argv.index(prompt)
            recorded_argv[prompt_index] = "<prompt>"
            _write_json(attempt / "launch.json", {
                "backend": "pi", "argv": recorded_argv, "cwd": str(cwd),
                "session_dir": recording.option(argv, "--session-dir"),
                "profile_sha256": self.profile.get("sha256"),
                "profile_event": ({**profile_event.to_dict(), "event_id": profile_event.event_id}
                                  if profile_event else None),
                "tool_scope": [spec["name"] for spec in adapter.specifications()] if adapter else [],
                "tool_socket": str(server.path.relative_to(self.session_root)) if server else None,
                "tool_extension": str(self._agent_extension.relative_to(self.session_root)) if server else None,
            })
            isolation.require_agent_isolation(self.profile)
            workspaces = self.session_root / "workspaces"
            workspace = workspaces / cwd.relative_to(workspaces).parts[0]
            if server is not None:
                argv, environment = isolation.agent_command(
                    argv, cwd=cwd, environment=environment, workspace=workspace,
                    session_root=self.session_root, backend="pi",
                    pi_tool_extension=self._agent_extension, pi_tool_socket=server.endpoint)
            else:
                argv, environment = isolation.agent_command(
                    argv, cwd=cwd, environment=environment, workspace=workspace,
                    session_root=self.session_root, backend="pi")
            with stdout_path.open("wb") as stdout_file, stderr_path.open("wb") as stderr_file:
                process = subprocess.Popen(argv, cwd=cwd, env=environment, shell=False,
                                           stdout=stdout_file, stderr=stderr_file, start_new_session=True)
                try:
                    return_code = process.wait(timeout=self.timeout)
                    status = "completed" if return_code == 0 else (
                        "interrupted" if return_code < 0 else "failed")
                except subprocess.TimeoutExpired:
                    status = "timed_out"
                    error_text = f"Agent role session exceeded timeout ({self.timeout:g}s)"
                    _stop_process(process)
                except _Interrupted as error:
                    status = "interrupted"
                    error_text = str(error)
                    _stop_process(process)
        except _Interrupted as error:
            status = "interrupted"
            error_text = str(error)
            _stop_process(process)
        except Exception as error:
            status = "failed"
            error_text = f"{type(error).__name__}: {error}"
        finally:
            for signum in previous_handlers:
                signal.signal(signum, signal.SIG_IGN)
            try:
                if server is not None:
                    server.close()
            except Exception as error:
                error_text = error_text or f"{type(error).__name__}: {error}"
                if status == "completed":
                    status = "failed"
            if server is not None:
                try:
                    from .tools import interrupt_unfinished
                    interrupt_unfinished(call_log)
                except Exception as error:
                    error_text = error_text or f"{type(error).__name__}: {error}"
            try:
                agent_launch.cleanup_request_after_process(environment, process)
            except Exception as error:
                error_text = error_text or f"{type(error).__name__}: {error}"
                status = "failed"
            try:
                self._archive_native(before_native, attempt, cwd)
            except Exception as error:
                error_text = error_text or f"{type(error).__name__}: {error}"
                status = "failed"
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)

        stdout = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.exists() else ""
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
        if error_text:
            stderr = (stderr + "\n" + error_text).strip()
            stderr_path.write_text(stderr + "\n", encoding="utf-8")
        if status == "completed" and process is not None and process.returncode < 0:
            status = "interrupted"
            try:
                error_text = f"Agent exited from {signal.Signals(-process.returncode).name}"
            except ValueError:
                error_text = "Agent exited from a signal"
            stderr = (stderr + "\n" + error_text).strip()
            stderr_path.write_text(stderr + "\n", encoding="utf-8")
        if status == "completed" and adapter is not None:
            registration = attempt / "analyzer_registration.json"
            try:
                registered = json.loads(registration.read_text(encoding="utf-8"))
                expected = {spec["name"] for spec in adapter.specifications()}
                valid = (registered.get("complete") is True
                         and expected <= set(registered.get("names", []))
                         and expected <= set(registered.get("active_names", []))
                         and not (expected & set(registered.get("missing", [])))
                         and not (expected & set(registered.get("inactive", []))))
            except (OSError, json.JSONDecodeError):
                valid = False
            if not valid:
                status = "failed"
                error_text = "Analyzer registered handshake was missing or incomplete"
                stderr = (stderr + "\n" + error_text).strip()
                stderr_path.write_text(stderr + "\n", encoding="utf-8")
        return {"status": status, "stdout": stdout, "stderr": stderr, "attempt_path": str(attempt)}

    def _install_extension(self, specs: list[dict[str, Any]]) -> None:
        import grp

        self._agent_extension.parent.mkdir(parents=True, exist_ok=True)
        gid = grp.getgrnam("ptobench-share").gr_gid
        encoded_specs = json.dumps(specs, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        file_tree.atomic_bytes(self._agent_extension, self._extension.read_bytes(), mode=0o440)
        file_tree.atomic_bytes(self._agent_specs, encoded_specs.encode("utf-8"), mode=0o440)
        for path in (self._agent_extension, self._agent_specs):
            os.chown(path, -1, gid)
            path.chmod(0o440)

    def _archive_extension(self, attempt: Path, specs: list[dict[str, Any]]) -> None:
        destination = attempt / "pi_tools"
        destination.mkdir()
        file_tree.atomic_bytes(destination / "pi_analyzer.ts", self._extension.read_bytes(), mode=0o440)
        _write_json(destination / "tool_specs.json", specs)

    def _save_failed_attempt(self, role, cwd, attempt, before_native, message):
        (attempt / "stdout.log").write_text("", encoding="utf-8")
        _write_text(attempt / "stderr.log", message + "\n")
        try:
            self._archive_native(before_native, attempt, cwd)
        except Exception as error:
            message += f"; native session archive failed: {type(error).__name__}: {error}"
            _write_text(attempt / "stderr.log", message + "\n")
        return {"status": "failed", "stdout": "", "stderr": message, "attempt_path": str(attempt)}

    def _native_snapshot(self) -> dict[Path, tuple[int, ...]]:
        native = self.session_root / "agent/native"
        native.mkdir(parents=True, exist_ok=True, mode=0o2770)
        if native.is_symlink() or not native.is_dir():
            raise ValueError("Pi native session directory is unavailable")
        result = {}
        for source in native.glob("*.jsonl"):
            with file_tree.open_file(source) as descriptor:
                result[source] = file_tree.file_version(os.fstat(descriptor))
        return result

    def _archive_native(self, before: dict[Path, tuple[int, ...]], attempt: Path, cwd: Path) -> None:
        native = self.session_root / "agent/native"
        if native.is_symlink() or not native.is_dir():
            raise ValueError("Pi native session directory is unavailable")
        for source in sorted(native.glob("*.jsonl")):
            with file_tree.open_file(source) as descriptor:
                if source in before and before[source] == file_tree.file_version(os.fstat(descriptor)):
                    continue
                with os.fdopen(os.dup(descriptor), "rb") as stream:
                    data = stream.read()
            try:
                header = json.loads(data.splitlines()[0])
            except (IndexError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(header, dict) or header.get("cwd") != str(cwd):
                continue
            destination = attempt / "native" / source.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            file_tree.atomic_bytes(destination, data, mode=0o440)

    @staticmethod
    def _handoff(stdout: str) -> dict[str, Any] | None:
        candidates = []
        for line in stdout.splitlines():
            try:
                event = json.loads(line)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "message_end":
                message = event.get("message")
                if isinstance(message, dict) and message.get("role") == "assistant":
                    content = message.get("content", [])
                    text = "".join(item.get("text", "") for item in content
                                   if isinstance(item, dict) and item.get("type") == "text")
                    parsed = _json_object(text)
                    if parsed is not None:
                        candidates.append(parsed)
        return candidates[-1] if candidates else None

    @staticmethod
    def _last_assistant_text(stdout: str) -> str:
        responses = []
        for line in stdout.splitlines():
            try:
                event = json.loads(line)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(event, dict):
                continue
            message = event.get("message")
            if event.get("type") != "message_end" or not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            content = message.get("content", [])
            value = "".join(item.get("text", "") for item in content
                            if isinstance(item, dict) and item.get("type") == "text")
            if value:
                responses.append(value)
        return responses[-1] if responses else stdout.strip()


class _ScopedAdapter:
    def __init__(self, adapter, names):
        self.adapter = adapter
        self.names = tuple(names)
        by_name = {spec["name"]: spec for spec in adapter.specifications()}
        self._specifications = [by_name[name] for name in self.names]

    def specifications(self):
        return json.loads(json.dumps(self._specifications, ensure_ascii=False))

    def call(self, name, arguments):
        if name not in self.names:
            raise PermissionError(f"tool is outside this role's scope: {name}")
        return self.adapter.call(name, arguments)


class _ToolBundle:
    def __init__(self, adapters):
        self.adapters = tuple(adapters)
        self._routes = {}
        for adapter in self.adapters:
            for spec in adapter.specifications():
                name = spec["name"]
                if name in self._routes:
                    raise ValueError("role tool scope contains a duplicate")
                self._routes[name] = adapter

    def specifications(self):
        return [spec for adapter in self.adapters for spec in adapter.specifications()]

    def call(self, name, arguments):
        if name not in self._routes:
            raise PermissionError(f"tool is outside this role's scope: {name}")
        return self._routes[name].call(name, arguments)


def _json_object(value: str) -> dict[str, Any] | None:
    text = value.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1)
    try:
        result = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(result, dict):
        return None
    try:
        json.dumps(result, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return None
    return result


class _Interrupted(Exception):
    pass


def _raise_interrupted(signum, _frame):
    raise _Interrupted(f"received signal {signum}")


def _stop_process(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        process.wait(timeout=5)


def threading_is_main_thread() -> bool:
    import threading
    return threading.current_thread() is threading.main_thread()


def _write_text(path: Path, value: str) -> None:
    file_tree.atomic_bytes(path, value.encode("utf-8"), mode=0o440)


def _write_json(path: Path, value: Any) -> None:
    _write_text(path, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
