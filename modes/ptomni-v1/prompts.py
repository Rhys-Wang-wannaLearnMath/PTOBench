"""Small, stable prompt framing for short PTOmni role sessions."""
from __future__ import annotations

import json
from typing import Any


_FULLSTACK_GUIDANCE = (
    "\n\nFull-stack workspace capabilities — do not limit optimization to Python `candidate/` alone: "
    "you may edit `candidate/` Python sources, 4-layer `candidate/tuning.json` v2 (`pypto` "
    "passes/planner/strategy/runtime, `ptoas_flags`, `ccec_*_flags`, `orch_cxx_flags`, `simpler` "
    "ring/AICPU), direct `.pto`/`.cpp` overrides under `candidate/ir_override/` (inspect "
    "`.benchmark_outputs/latest_ir/`), and sparse toolchain source overlays under "
    "`candidate/toolchain/` (`pypto_python`, `pypto_cpp`, `pto_isa`, `simpler`) backed by clean "
    "read-only sources at `../../pto_stack_src/` (`$PTOBENCH_STACK_SRC_ROOT`). Read "
    "`.benchmark_context/TOOLCHAIN_GUIDE.md` early and iterate on CPU at 0 hardware-action budget "
    "via `ptobench-toolchain` (`compile`, `lock-ir`, `checkout`, `diff`, `build`, `status`) before "
    "calling `ptobench evaluate .`."
)


def role_prompt(role: str, task_context: Any, *, correction: str | None = None) -> str:
    if isinstance(task_context, str):
        context = task_context
    else:
        context = json.dumps(task_context, ensure_ascii=False, allow_nan=False, indent=2)
    prompt = (
        f"You are the {role} role in a PTOmni run. Complete only the task in the context.\n"
        "Return your structured handoff as one JSON object in your final assistant message. "
        "Do not wrap it in Markdown fences.\n\n"
        "Task context:\n" + context
    )
    if isinstance(task_context, dict) and task_context.get("task_context_file"):
        prompt += (
            f"\n\nRead `{task_context['task_context_file']}` for the complete task context before acting. "
            "The file preserves the full context without embedding it in this launch prompt."
        )
    if role == "Assembler" and isinstance(task_context, dict) and task_context.get("dossier_mount"):
        prompt += (
            "\n\nRead the read-only round dossier at .ptomni_dossier/dossier.json and its referenced "
            "snapshots and diffs. If you need to compose a Candidate and the Host has not supplied a "
            "composition_workspace_ref yet, return only {\"request_composition\": true}; the Host will "
            "provide a fresh workspace. When the Host supplies composition_workspace_ref, finish the "
            "composition and evaluate it before selecting it.\n\n"
            "For every final handoff, return a final AssemblerDecision as one JSON object with exactly "
            "these top-level fields: selected_candidate_ref, selected_workspace_ref, source_candidates, "
            "composition_attempted, composition_workspace_ref, composition_evaluate_ref, decision_reason, "
            "evidence_refs, next_parent_candidate_ref, status. Do not return a narrative report schema or "
            "include request_composition in a final decision. Copy Candidate, Workspace, and Event refs "
            "exactly from the dossier, task context, and ptobench action results. source_candidates must "
            "list every tuner Candidate from the dossier exactly once. For a passing selection, set "
            "selected_candidate_ref and selected_workspace_ref to the same evaluated Candidate, set "
            "next_parent_candidate_ref to that Candidate, use status=\"pass\", and include the matching "
            "passing Evaluate EventRef in evidence_refs. If selecting the composed Candidate, set "
            "composition_attempted=true, copy its workspace into composition_workspace_ref, and copy its "
            "passing Evaluate EventRef into composition_evaluate_ref; the selected Candidate and Workspace "
            "must match those refs. Otherwise set composition_attempted=false and both composition refs to "
            "null. If no Candidate has a passing Evaluate, leave selected and next-parent refs null and use "
            "status=\"fail\" or \"incomplete\" with the reason. Do not recursively scan the Session, "
            "search unrelated archives, or probe CLI behavior; use the supplied dossier and cite its refs."
        )
    if role == "Assembler":
        prompt += _FULLSTACK_GUIDANCE
    if role == "Lead":
        prompt += (
            "\n\nRoundPlan team contract: Round 0 requires Compute, Dataflow, and Schedule exactly once. "
            "In later rounds choose a nonempty subset based on the work that needs doing, preserve your chosen "
            "order, and define tasks only for those roles. There is no target team size. "
            "Return one flat RoundPlan object (no wrapper) with the required top-level fields: "
            "schema_version, run_id, session_id, case_id, round_id, parent_candidate_ref, "
            "problem_statement, success_criteria, selected_tuners, tuner_tasks, allowed_actions, "
            "profile_policy, challenger_trigger, and stop_conditions. Copy "
            "task_context.run_state.current_candidate verbatim into parent_candidate_ref, and set "
            "profile_policy to {required: true, mode: \"combined\", parent: true}. Do not add other "
            "top-level fields. success_criteria and stop_conditions must be nonempty arrays of strings; "
            "use the exact role strings `Compute`, `Dataflow`, and `Schedule` in selected_tuners and "
            "tuner_tasks. tuner_tasks must be an object keyed by the selected tuner roles, with each value containing "
            "task, primary_mechanism, and secondary_mechanisms. primary_mechanism must exactly match the "
            "role using the lowercase values compute, dataflow, or schedule. The mechanism vocabulary is exactly "
            "`compute`, `dataflow`, and `schedule`; secondary_mechanisms may contain only the other two values, "
            "with no duplicates, or be an empty list. allowed_actions may contain only the "
            "documented action names tuner_evaluate, assembler_evaluate, assembler_profile, and "
            "assembler_analyzer_roles. challenger_trigger must be a string. Do not call tools or edit "
            "the Candidate while producing the Lead plan."
        )
        prompt += " Tuner Profile is a built-in capability and is not controlled by allowed_actions."
    if isinstance(task_context, dict) and (task_context.get("wiki_available")
                                           or task_context.get("wiki_tool_available")):
        prompt += (
            "\n\nThe frozen PTO Wiki is available through the read-only `wiki_search` tool. "
            "Query it when useful; returned hits include source_refs and applicability. "
            "Treat no_match or not_applicable as an explicit evidence limit."
        )
    if role == "Curator":
        prompt += (
            "\n\nTreat case_memory and round_records as read-only facts. Keep facts separate from hypotheses, "
            "preserve prior history, and cite only supplied source refs. Return exactly these JSON fields: "
            "round_id, updated_summary, round_entry, source_refs. Both updated_summary and round_entry must "
            "be non-null JSON values; use strings, objects, or arrays as needed. source_refs must be a "
            "nonempty list of existing in-Run record paths. The Host commits this update atomically."
        )
    if role == "Challenger":
        prompt += (
            "\n\nYou have no Candidate workspace, Analyzer, Profile, or PTOBench action. Review only the "
            "supplied claims and evidence. Return exactly these JSON fields: round_id, trigger_reasons, "
            "strongest_counterexample, alternative_explanations, missing_evidence, discriminating_check, "
            "source_refs, status. Do not decide or veto Candidate selection."
        )
    if role in {"Compute", "Dataflow", "Schedule"}:
        prompt += (
            "\n\nReturn a Tuner handoff JSON object with exactly these fields: hypothesis, changes, rationale, "
            "observed_evidence, analyzer_refs, and limitations. Describe the changes and uncertainty. "
            "hypothesis and rationale must be nonempty strings; changes and limitations must be lists of strings; "
            "observed_evidence and analyzer_refs must be lists of JSON objects. "
            "You may call `ptobench evaluate` on your assigned Candidate workspace, and you may call "
            "`ptobench profile` on that same assigned Candidate workspace "
            "whenever its current evidence needs a hardware measurement. A successful Profile is automatically "
            "made current for your bound Analyzer tools; use those tools again after profiling. Do not call "
            "`ptobench fork` or act on another workspace. Use the bound Analyzer tools for diagnostics. "
            "Do not supply Candidate digests, Event identities, correctness, latency, or a result status; "
            "the Host derives those facts from the Session ledger."
            + _FULLSTACK_GUIDANCE
        )
    if correction:
        prompt += "\n\nYour previous response could not be parsed as a JSON object. " + correction
    return prompt
