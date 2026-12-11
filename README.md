# Investigator Agent

Investigator Agent is a Python command-line tool for troubleshooting retrieval-augmented generation (RAG). Ask it a question about retrieval or why a model missed evidence. It searches two research papers and returns either an answer with PDF page citations or an explanation of what evidence is missing.

The project is a capstone that brings together a support workflow, document retrieval, observability, and evaluation. The small corpus makes it possible to follow an answer back to the exact passage and distinguish a retrieval failure from a synthesis failure.

## Try the two starter questions

| Question | Expected result |
| --- | --- |
| My retriever found the right passage, but the model missed it. Could its position in the prompt matter? | Explain why the position of evidence can affect performance and cite *Lost in the Middle*, physical PDF page 1. |
| What chunk size should I use for my company’s support docs? | Explain that the papers cannot establish a chunk size for that corpus and suggest comparing sizes using representative documents and questions. |

From the project directory, create a virtual environment with Python 3.12 and install the dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

OpenAI is the default generation provider on Release 2. Set `OPENAI_API_KEY` in your shell or in the project's Git-ignored `.env`. The first retrieval downloads the embedding model if it is absent from the local cache.

```bash
python -m agent --provider openai --starter-cases
python -m agent --provider openai "Could evidence position affect my model's answer?"
```

For local generation, start Ollama, pull the model, and select it explicitly.

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
python -m agent --provider ollama --starter-cases
```

## How a question runs

1. **Prepare the evidence.** The [paper manifest](papers/manifest.json) records the source IDs, PDF checksums, and page counts for *Dense Passage Retrieval for Open-Domain Question Answering* and *Lost in the Middle*.
2. **Retrieve passages.** [The retriever](retrieval.py) chunks each PDF page independently, caches its embeddings, and ranks passages against the query. Each passage retains its source and one-based physical PDF page.
3. **Synthesize and verify.** [The agent](agent.py) makes one synthesis call when retrieval returns passages. The model writes a supported answer or explains the evidence gap. Python validates the model's passage references and turns them into citations. If retrieval returns no passages, Python returns `insufficient_evidence` without calling the generation model.
4. **Trace the run.** With both `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` set, the CLI prints a trace ID for each question. The trace shows retrieval and synthesis timings, retrieved source IDs and pages, and the outcome.

To inspect retrieval by itself, run:

```bash
python -m retrieval "Could evidence position affect my model's answer?"
```

## Evaluation and CI

The [evaluation runner](evals/README.md) saves the response, retrieved passages, and trace ID for each case. It checks the expected outcome, whether expected evidence was retrieved and cited, and whether citations resolve to returned pages. Human reviewers can assess answer correctness, citation support, and appropriate escalation. An optional OpenAI judge scores the saved responses in a separate pass.

```bash
mkdir -p .runtime/evals
python -m evals.run run --provider openai > .runtime/evals/release1.json
python -m evals.judge .runtime/evals/release1.json > .runtime/evals/release1-judged.json
```

[GitHub Actions](.github/workflows/ci.yml) compiles the Python files and tests the cited-answer and evidence-gap paths with fixed retrieval and model responses. Run the same checks locally. They require no model download or API credentials.

```bash
python -m pip check
python -m compileall -q agent.py mcp_retrieval.py openai_backend.py retrieval.py evals tests
python -m unittest discover -s tests -v
```

To run the full Release 1 demo, evaluation, and smoke tests in one command, run `bash run-release1.sh` from the project root with OpenAI configured. [Demo script](run-release1.sh)

## Releases

- **Release 1** runs the complete CLI workflow with direct retrieval, page-level citations, optional Langfuse tracing, evaluation, and CI. See the [proposal](PROPOSAL-RELEASE-1.md) and [implementation plan](IMPLEMENTATION-PLAN-RELEASE-1.md).
- **Release 2** adds a read-only Model Context Protocol (MCP) interface for the same retriever. The agent and an independent MCP client can discover and call the search tool. The evaluation runner compares direct and MCP runs for retrieval parity, answer quality, and failure handling. See the [proposal](PROPOSAL-RELEASE-2.md) and [implementation plan](IMPLEMENTATION-PLAN-RELEASE-2.md).

Run the starter cases through the MCP tool from this branch:

```bash
python -m agent --retriever mcp --starter-cases
```
