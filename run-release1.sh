#!/usr/bin/env bash
set -e

py=.venv/bin/python
mkdir -p .runtime/evals
out=$(mktemp -d .runtime/evals/release1.XXXXXXXX)

# 1. Show the corpus manifest and starter cases
cat papers/manifest.json evals/starter-cases.json

# 2. Retrieve and display the top passages
"$py" -m retrieval "My retriever found the right passage, but the model missed it. Could its position in the prompt matter?"

# 3–4. Run both questions and display their answers and Langfuse trace IDs
"$py" -m agent --provider openai --starter-cases

# 5. Save the evaluation, then have the OpenAI judge score the saved answers
"$py" -m evals.run run --provider openai > "$out/evaluation.json"
"$py" -m evals.judge "$out/evaluation.json" > "$out/judged.json"

# 6. Run the same build and smoke tests that CI runs
"$py" -m pip check
"$py" -m compileall -q agent.py openai_backend.py retrieval.py evals tests
"$py" -m unittest discover -s tests -v

printf '\nEvaluation reports saved in %s/%s\n' "$PWD" "$out"
