# Release 1 agent evaluation

Run the evaluation from the project root with the virtual environment active. The agent and evaluation runner default to OpenAI. Set `OPENAI_API_KEY` in the project's Git-ignored `.env` or in your shell.

```bash
python -m evals.run run > /tmp/investigator-eval.json
```

The report contains the expected behavior, the agent's response, the passages retrieved on that run, and the Langfuse trace ID when configured. Each evidence check shows whether the expected PDF page was retrieved and cited. If an expected citation includes a `quote`, the retrieval check also requires that quote on a retrieved passage from the page, with whitespace normalized.

Use `--cases path/to/cases.json` for a human-authored suite. The [starter file](starter-cases.json) shows the case format. Give each case a unique ID, a question, an expected outcome, an expected behavior rubric, and expected citations. Use a manifest source ID and a one-based physical PDF page for each citation. Include an empty citation list for insufficient-evidence cases.

## Review a run

The runner checks the outcome and source references automatically. Review answer correctness and claim support against the recorded passages. For an insufficient-evidence case, check that the response explains the gap and identifies a way to resolve it when the rubric calls for one. A matching citation page is evidence of source coverage. The reviewer determines whether the passage supports the answer.

Save a JSON review with the report's `run_id`, a `reviewer` name or role, and a `cases` object keyed by case ID. Give answerable cases Boolean `answer_correctness` and `citation_support` fields. Give insufficient-evidence cases a Boolean `appropriate_escalation` field. Add a short `note` to each review. You can review a subset and leave other cases pending.

```bash
python -m evals.run review /tmp/investigator-eval.json /tmp/reviews.json \
  > /tmp/investigator-eval-reviewed.json
```

Keep reports local when they contain private support questions or excerpts.

## CI smoke checks

GitHub Actions compiles the Python files and runs both smoke cases on pushes and pull requests. The tests exercise the agent CLI with fixed retrieval and model responses. Run the same checks locally with the virtual environment active.

```bash
python -m pip check
python -m compileall -q agent.py mcp_retrieval.py openai_backend.py retrieval.py evals tests
python -m unittest discover -s tests -v
```

Run the live evaluation separately with Ollama running. The report is saved under `.runtime/evals/`, which Git ignores.

```bash
mkdir -p .runtime/evals
python -m evals.run run --provider ollama > .runtime/evals/step-6-starter.json
```

## Evaluate with OpenAI

The default run generates candidate answers through OpenAI. The runner checks the outcomes and citations and saves the candidates. The judge reads that saved report. Both OpenAI commands send the selected questions and evidence or responses to the OpenAI API.

```bash
mkdir -p .runtime/evals
python -m evals.run run > .runtime/evals/openai-candidates.json
python -m evals.judge .runtime/evals/openai-candidates.json > .runtime/evals/openai-judged.json
```

You can also judge a saved Ollama run. `OPENAI_GENERATION_MODEL` and `OPENAI_JUDGE_MODEL` override the default generation and judge models. Judge results are recorded separately from automatic checks and human reviews. Compare them with human labels before using them as a release gate.

## Compare direct and MCP retrieval in Release 2

Install the project requirements. Use `--retriever mcp` to start the local MCP server from the CLI. An independent client can launch `python -m mcp_retrieval` over stdio and call `search_papers`. Direct retrieval is the default, and `--provider ollama` selects local generation in either mode.

```bash
python -m agent --retriever mcp --starter-cases

mkdir -p .runtime/evals/release2
python -m evals.run run --retriever direct --cases evals/release2-cases.json \
  > .runtime/evals/release2/direct.json
python -m evals.run run --retriever mcp --cases evals/release2-cases.json \
  > .runtime/evals/release2/mcp.json
python -m evals.compare .runtime/evals/release2/direct.json .runtime/evals/release2/mcp.json \
  > .runtime/evals/release2/comparison.json
```

The [Release 2 dataset](release2-cases.json) contains the two original starter cases and eight draft questions for human review. Review each saved report using the same rubric. For a comparison of reviewed results, pass the reviewed JSON files to `evals.compare`. The comparison reports exact ordered-passage matches, timings, and previously passing cases that failed in MCP mode. A case marked `needs_review` has pending semantic review. The MCP startup time includes subprocess launch and discovery. The first tool call includes initialization of the embedding model. The warm median excludes the first question.

Langfuse shows the `search_papers` tool observation under `retrieve-paper-passages`. The trace records metadata such as source IDs, physical pages, timing, and any failure category. The local evaluation reports provide the passages and responses for human review.
