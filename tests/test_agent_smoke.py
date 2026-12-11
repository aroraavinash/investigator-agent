"""Exercise the agent CLI with fixed retrieval and model responses."""

import json
import sys
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from unittest.mock import patch

import agent


STARTER_CASES = {
    case["id"]: case
    for case in json.loads(agent.STARTER_CASES.read_text(encoding="utf-8"))
}
PASSAGES = [
    {
        "source_id": "lost-in-the-middle",
        "title": "Lost in the Middle: How Language Models Use Long Contexts",
        "page": 1,
        "text": "Performance can degrade when relevant information is in the middle of a long context.",
    }
]


class AgentSmokeTests(unittest.TestCase):
    def _run_cli(self, query, decision, *, ollama=False):
        stdout = StringIO()
        client = object()
        response = (json.dumps(decision), {})
        args = ["--provider", "ollama"] if ollama else []
        with (
            patch.object(sys, "argv", ["agent", *args, query]),
            patch.object(agent, "openai_client", return_value=nullcontext(client)) as openai_client,
            patch.object(agent, "structured_response", return_value=response) as openai_response,
            patch.object(agent, "configured_tracing", return_value=None),
            patch.object(agent, "search", return_value=PASSAGES) as search,
            patch.object(agent, "_decide", return_value=response) as decide,
            redirect_stdout(stdout),
        ):
            agent.main()

        search.assert_called_once_with(query)
        if ollama:
            decide.assert_called_once_with(query, PASSAGES)
            openai_client.assert_not_called()
            openai_response.assert_not_called()
        else:
            decide.assert_not_called()
            openai_client.assert_called_once_with()
            openai_response.assert_called_once()
            self.assertIs(openai_response.call_args.args[0], client)
            self.assertEqual(openai_response.call_args.kwargs["payload"]["question"], query)
        return json.loads(stdout.getvalue())

    def test_answer_includes_required_physical_page_citation(self):
        case = STARTER_CASES["evidence-position"]
        answer = "The paper found that evidence position can affect performance."
        result = self._run_cli(case["query"], {
            "outcome": "answer", "message": answer, "references": [1],
        })

        self.assertEqual(result, {
            "outcome": case["expected_outcome"],
            "answer": answer,
            "escalation_reason": None,
            "citations": [
                {
                    "source_id": citation["source_id"],
                    "title": PASSAGES[0]["title"],
                    "page": citation["pdf_page"],
                }
                for citation in case["expected_citations"]
            ],
        })

    def test_insufficient_evidence_returns_escalation_reason(self):
        case = STARTER_CASES["corpus-specific-chunk-size"]
        reason = "Compare chunk sizes using representative support documents and questions."
        result = self._run_cli(case["query"], {
            "outcome": "insufficient_evidence", "message": reason, "references": [],
        }, ollama=True)

        self.assertEqual(result, {
            "outcome": case["expected_outcome"],
            "answer": None,
            "escalation_reason": reason,
            "citations": [],
        })
