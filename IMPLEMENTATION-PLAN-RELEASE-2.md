# Release 2 Implementation Plan

## Goal

Expose the two-paper retriever as one read-only Model Context Protocol (MCP) tool. The CLI can discover and call it, and another MCP client can use it independently. Release 2 should preserve the cited-answer and evidence-gap behavior defined in the [Release 1 plan](IMPLEMENTATION-PLAN-RELEASE-1.md).

## How a query will run

1. The agent starts the configured local MCP server over stdio and uses `tools/list` to find the expected `search_papers` tool. It verifies the advertised contract and stores it for the session.
2. Python calls `search_papers` once for the question. The server delegates to [retrieval.search](retrieval.py) and returns ranked passages with `source_id`, `title`, a 1-indexed physical PDF `page`, and `text`.
3. After validating the tool response, [agent.investigate](agent.py) gives the passages to Ollama or OpenAI in one synthesis step. The agent resolves the model's passage IDs to actual sources and pages before returning an answer. An empty result produces an evidence-gap response without synthesis. A timeout, unavailable tool, or invalid tool response produces an explicit retrieval error without synthesis.

The CLI will use the proposed `--retriever direct|mcp` option independently of `--provider ollama|openai`. Direct search remains the default and comparison baseline. Python selects the configured tool. Local MCP discovery needs no extra LLM call. Model-driven tool routing, additional tools, and remote hosting are outside this release.

## Build order

| Step | What to build | How to verify it |
| --- | --- | --- |
| **1. Serve retrieval over MCP** | Add a local stdio server using the official Python SDK. Pin the tested SDK version in the dependency manifest. Expose `search_papers` with a nonempty query, a bounded integer limit defaulting to five, and a structured passage response. Reuse the corpus, page numbering, chunking, ranking, and cache. Keep protocol messages on stdout and logs on stderr. | An independent MCP client lists the tool and retrieves a page 1 passage from *Lost in the Middle* for the starter question. An invalid request returns a tool error. |
| **2. Connect the agent** | Use a small client adapter and pass the selected retriever to the same investigation function used by the CLI and evaluator. Start one server per CLI or evaluation run, discover the expected tool once per session, use bounded timeouts, and close the subprocess when the run ends. Surface MCP failures explicitly in the CLI and evaluator. | Run both starter questions in each retrieval mode. Check that citation mapping still uses the returned passages and that an MCP failure skips synthesis and exits the single-query CLI with an error. |
| **3. Trace the MCP boundary** | Keep one Langfuse trace per question using the existing SDK integration. Add MCP call timing and status under the retrieval span. For startup or discovery failures, capture the failed phase in the local report and trace when available. Record retrieval mode, tool name, returned source IDs and pages, and a sanitized error category. | The demo traces show the MCP call, evidence metadata, and outcome for a successful query, and a retrieval failure for a controlled error. Raw questions, excerpts, answers, and credentials stay out of trace metadata. |
| **4. Compare direct and MCP runs** | Extend [the starter suite](evals/starter-cases.json) and [evaluation runner](evals/run.py). Save paired reports with the retrieved passages, automatic checks, human review, and trace IDs where available. Score saved candidates with [the optional OpenAI judge](evals/judge.py) when useful. | The paired reports identify whether a failure came from the MCP exchange, evidence retrieval, or the answer's use of evidence. |
| **5. Add deterministic CI coverage** | Retain the Release 1 smoke cases. Exercise the MCP client and tool contract over a real local stdio session with fixed retrieval and fixed synthesis responses. Cover the happy path, empty evidence, malformed response, and a server failure or timeout. | CI runs without API credentials or model downloads. It fails if page metadata, required citation, escalation, or error handling regresses. Run the live comparison separately. |

## Evaluation criteria

Use a versioned suite of at least ten human-authored questions, including the two starter cases. Cover both PDFs, paraphrased questions, and plausible questions that the corpus cannot answer. Include at least four answerable and four insufficient-evidence cases. Each answerable case records the expected finding and required source and physical page, plus a short supporting excerpt where it helps disambiguate. Each insufficient-evidence case records the missing evidence and any practical next step expected from the agent.

| Criterion | How to measure it | Proposed release gate |
| --- | --- | --- |
| **Tool contract and retrieval parity** | Compare ordered passage lists for the same questions and limit, including text, title, source ID, and physical page. Check expected evidence in the top five on answerable cases. | Exact direct/MCP passage parity. The position-of-evidence starter retrieves *Lost in the Middle*, page 1. Resolve or document any pre-existing evidence miss before approving the comparison. |
| **Answer correctness** | A reviewer checks whether each answer addresses the question, captures the expected finding, and stays within what the papers establish. Report passes over answerable cases. | The starter passes and no previously passing case regresses relative to the reviewed direct baseline. |
| **Citation validity and support** | Automatically validate every cited source/page against that run's retrieved passages. A reviewer checks that cited evidence supports the answer's material claims. Report automatic validity and human support separately. | All citations resolve. The answerable starter cites the expected page and passes human support review. No previously passing support case regresses. |
| **Appropriate escalation** | Check the outcome, absence of answer and citations, and presence of a reason. A reviewer checks that the reason explains the evidence gap and offers the expected next step. Report passes over insufficient-evidence cases. | The chunk-size starter passes and no previously passing escalation case regresses. |
| **Failure handling** | Test missing tool, timeout or subprocess exit, malformed payload, and valid empty results. Assert zero synthesis calls in these cases. | Every fixture passes. Operational errors surface as retrieval failures. Valid empty results produce `insufficient_evidence`. |
| **Latency and observability** | Report cold startup/discovery separately from warm retrieval. Compare paired timings, synthesis usage, and call counts. Save example trace IDs for success and MCP failure when Langfuse is configured. | One discovery per MCP session, one search per question, and at most one synthesis step per question. Report timing overhead and investigate outliers before sign-off. |

### Run and review the comparison

Run both modes against the same dataset revision, PDFs, passage limit, generation provider/model, prompt, and rubric. Record the code commit, run IDs, retrieval mode, provider/model, per-case timings and results, and review statuses. Approve the direct baseline after reviewing its results. Report numerator and denominator for each outcome and flag missing reviews or execution errors as incomplete or failed.

Use the existing deterministic checks and human review to decide release readiness. If the OpenAI judge is used, run it on the saved candidates and compare its labels with human labels. Inspect disagreements before considering it for any automated gate. Keep detailed reports in Git-ignored `.runtime/evals/` and summarize counts and pass/fail decisions in the release review. See [Langfuse experiment comparison](https://langfuse.com/docs/evaluation/experiments/compare-experiments).

## Protocol references

- [MCP tools and schemas](https://modelcontextprotocol.io/specification/latest/server/tools)
- [MCP transport overview](https://modelcontextprotocol.io/specification/latest/basic/transports)
