# Release 1 agent evaluation

Run the evaluation from the project root with the virtual environment active and Ollama running.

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
python -m compileall -q agent.py retrieval.py evals tests
python -m unittest discover -s tests -v
```

Run the live evaluation separately with Ollama running. The report is saved under `.runtime/evals/`, which Git ignores.

```bash
mkdir -p .runtime/evals
python -m evals.run run > .runtime/evals/step-6-starter.json
```

## Evaluate with OpenAI

Set `OPENAI_API_KEY` in the project’s Git-ignored `.env` or in your shell. Use `--provider openai` to generate candidate answers through OpenAI. The runner checks the outcomes and citations and saves the candidates. The judge reads that saved report. Both OpenAI commands send the selected questions and evidence or responses to the OpenAI API.

```bash
mkdir -p .runtime/evals
python -m evals.run run --provider openai > .runtime/evals/openai-candidates.json
python -m evals.judge .runtime/evals/openai-candidates.json > .runtime/evals/openai-judged.json
```

You can also judge a saved Ollama run. `OPENAI_GENERATION_MODEL` and `OPENAI_JUDGE_MODEL` override the default generation and judge models. Judge results are recorded separately from automatic checks and human reviews. Compare them with human labels before using them as a release gate.
