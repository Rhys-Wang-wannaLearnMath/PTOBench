# PTO Wiki workflow

This offline three-stage Pi workflow reorganizes only the files listed in
`../clean_wiki/INPUT_MANIFEST.json` into the standalone `../pypto_wiki/` knowledge
base. It does not call PTOBench or run NPU workloads.

## Run

Fill `PTO_WIKI_API_KEY` in the ignored `.env`, then run from the PTOBench root:

```sh
python pto_wiki/pto_wiki_pipeline/workflow.py check
python pto_wiki/pto_wiki_pipeline/workflow.py run
```

The configured agent is Pi CLI (`pi --print`) with `gpt-6-astra`, high reasoning
(`--thinking high`), and the configured `PTO_WIKI_BASE_URL` over `openai-responses`.
Stage 1 (`Map`) and Stage 3 (`Review`) run with read-only tools (`--tools read,grep,find,ls`);
Stage 2 (`Organize`) restricts writes strictly inside `candidate_pypto_wiki/` via a
run-local write guard extension. The API key is parsed as a literal value, passed only
via environment variable (`$PTO_WIKI_API_KEY`), and never written to disk or provenance.

## Workflow

1. **Map:** group sources into a small set of topics and identify exact duplicate
   candidates. A local check requires complete manifest coverage.
2. **Organize:** create a candidate `pypto_wiki`, preserving source explanations,
   code, tables, and distinctions between versions or contexts. Local checks
   validate the output paths and source map.
3. **Review:** a separate Pi call checks coverage, preservation, claims, and
   navigation. If it finds issues, the organizer may revise twice; a remaining
   finding stops publication.

Every stage rechecks the input hashes. A changed input stops the workflow. The
candidate and intermediate responses stay in ignored `.work/<run-id>/`. Only a
passing review replaces `pypto_wiki`; the previous version is retained in that
run's `previous_pypto_wiki/` directory. Mapping, source map, review, and
configuration metadata are retained under `provenance/<run-id>/`.

Stage instructions are in `prompts/`; content rules and data boundaries are in
`design/README.md`.
