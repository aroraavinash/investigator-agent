# Investigator Agent

## Release 2 proposal

Make the Investigator Agent's research tool reusable through the Model Context Protocol (MCP). Release 1 connects the command-line agent directly to its two-paper retriever. Release 2 exposes that same search as a local, read-only tool called `search_papers`. The Investigator Agent and an independent MCP client can both discover and use it. The user still gets a cited answer or an explanation of what evidence is missing. [Release 1 proposal](PROPOSAL-RELEASE-1.md) · [MCP tools specification](https://modelcontextprotocol.io/specification/latest/server/tools)

## What Release 2 adds

| Area | Release 2 proposal |
| --- | --- |
| **Tool discovery** | The CLI connects to a configured local MCP server over stdio and discovers `search_papers` when the session starts. Python selects the tool and calls it once per question. |
| **Research retrieval** | The tool reuses the existing corpus and search implementation. It returns ranked excerpts with their source IDs, titles, and 1-indexed physical PDF pages. Direct search remains the CLI default and the evaluation baseline. |
| **Answer synthesis** | OpenAI is the default generation provider, with Ollama available by explicit selection. The model uses the retrieved passages to write a cited answer or explain the evidence gap. Python validates the citation references against the returned passages. |
| **Observability** | A Langfuse trace shows the query's retrieval and synthesis steps, including MCP call timing and status. A tool failure is reported as a retrieval error. An empty successful search produces an evidence-gap response. Both cases skip synthesis. |
| **Evaluation and CI** | Compare direct and MCP runs on the same questions using the same generation model. Keep CI repeatable with fixed retrieval and synthesis responses over a real local MCP connection. Run the live comparison separately and save the reports. |

The demo runs locally with one tool. Remote hosting, additional tools, and model-driven tool selection are outside the release scope.

## How we will evaluate it

Use at least ten human-authored questions covering both PDFs, with at least four answerable and four insufficient-evidence cases. Include both Release 1 starter questions. Use the same corpus, dataset revision, model, prompt, and rubric for the direct and MCP runs. [Langfuse experiment comparison](https://langfuse.com/docs/evaluation/experiments/compare-experiments)

| Criterion | What success looks like |
| --- | --- |
| **Tool discovery and evidence** | An independent MCP client can list and call `search_papers`. Direct and MCP retrieval return the same ordered passages and page metadata for the same inputs. The evidence-position starter retrieves *Lost in the Middle*, physical page 1. |
| **Answer correctness and citations** | The evidence-position starter answers the question and cites page 1. Every citation resolves to retrieved evidence. A human reviewer confirms that cited passages support material claims and that previously passing cases still pass. |
| **Appropriate escalation** | The company-specific chunk-size starter explains why the papers cannot establish a size for that corpus and proposes comparing sizes using representative documents and questions. Previously passing escalation cases still pass. |
| **Failure handling and latency** | Deterministic tests cover a missing tool, a timeout or subprocess failure, a malformed result, and a valid empty result. The comparison reports startup and discovery separately from warm retrieval. Demo traces identify where an MCP call succeeded or failed. |

The generation model writes the candidate response during each evaluation run. Deterministic checks verify structure and references. Human review decides whether the response is correct, supported, or appropriately escalated. A separate, optional OpenAI judge can score saved responses. Compare its judgments with human reviews before using it as a release gate.

## Demo

1. Discover and call `search_papers` from an independent MCP client.
2. Run both starter questions through the Investigator Agent in MCP mode. Show the page 1 citation for the evidence-position question and the evidence gap for the chunk-size question.
3. Open the matching Langfuse traces and compare the direct and MCP evaluation reports.

See the [Release 2 implementation plan](IMPLEMENTATION-PLAN-RELEASE-2.md) for build steps and release gates.
