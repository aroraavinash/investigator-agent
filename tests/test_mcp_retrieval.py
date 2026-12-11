"""Exercise the MCP protocol across a real local stdio subprocess."""

import json
import os
import sys
import unittest
from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from anyio import run
from mcp import Client, StdioServerParameters
from mcp.server import MCPServer
from mcp.types import CallToolResult

from mcp_retrieval import MCPRetriever, MCPRetrievalError, TOOL_NAME, build_server

if __name__ != "__main__":
    import agent


PASSAGES = [{
    "source_id": "lost-in-the-middle",
    "title": "Lost in the Middle: How Language Models Use Long Contexts",
    "page": 1,
    "text": "Performance can degrade when relevant information is in the middle of a long context.",
}]


def fixture(mode):
    def search(query, *, limit):
        if mode == "exit":
            os._exit(4)
        if mode == "empty":
            return []
        return PASSAGES[:limit]

    server = build_server(search)
    if mode == "missing":
        return MCPServer("missing-search")
    if mode == "malformed":
        async def malformed(*args, **kwargs):
            return CallToolResult(content=[], structured_content={"passages": [{"page": 0}]})

        server.call_tool = malformed
    return server


class MCPRetrievalTests(unittest.TestCase):
    def _server(self, mode):
        return StdioServerParameters(
            command=sys.executable,
            args=[str(Path(__file__).resolve()), mode],
            env={"PYTHONPATH": str(Path(__file__).resolve().parents[1])},
        )

    def test_independent_client_lists_and_calls_tool(self):
        async def verify():
            async with Client(self._server("answer"), read_timeout_seconds=20) as client:
                tools = (await client.list_tools()).tools
                self.assertEqual([tool.name for tool in tools], [TOOL_NAME])
                self.assertTrue(tools[0].annotations.read_only_hint)
                result = await client.call_tool(TOOL_NAME, {"query": "Could position matter?"})
                self.assertFalse(result.is_error)
                self.assertEqual(result.structured_content["passages"], PASSAGES)
                invalid = await client.call_tool(TOOL_NAME, {"query": " ", "limit": 0})
                self.assertTrue(invalid.is_error)

        run(verify)

    def test_agent_synthesizes_with_valid_citation_and_reuses_the_process(self):
        response = json.dumps({"outcome": "answer", "message": "Yes.", "references": [1]})
        with ExitStack() as stack, patch.object(agent, "search") as direct:
            retriever = MCPRetriever(stack, self._server("answer"), timeout=20)
            generator = Mock(model="fixed", **{"decide.return_value": (response, {})})
            for query in ("Could position matter?", "Does the middle matter?"):
                result = agent.investigate(query, generator=generator, mcp_retriever=retriever)
                self.assertEqual(result["citations"][0]["page"], 1)
                self.assertEqual(result["citations"][0]["source_id"], "lost-in-the-middle")
                generator.decide.assert_called_with(query, PASSAGES)
            self.assertEqual(retriever.call_count, 2)
            self.assertEqual(retriever.discovery_count, 1)
            direct.assert_not_called()

    def test_empty_results_skip_synthesis(self):
        with ExitStack() as stack:
            retriever = MCPRetriever(stack, self._server("empty"), timeout=20)
            generator = Mock()
            result = agent.investigate("Any evidence?", generator=generator, mcp_retriever=retriever)
            self.assertEqual(result["outcome"], "insufficient_evidence")
            self.assertEqual(result["citations"], [])
            self.assertTrue(result["escalation_reason"])
            generator.decide.assert_not_called()

    def test_cli_reports_mcp_failure_without_an_answer(self):
        stdout, stderr = StringIO(), StringIO()
        generator = Mock()
        server = self._server("missing")
        with (
            patch.object(sys, "argv", ["agent", "--retriever", "mcp", "Any evidence?"]),
            patch.object(agent, "configured_tracing", return_value=None),
            patch.object(agent, "generation_provider", return_value=nullcontext(generator)),
            patch.object(agent, "MCPRetriever", side_effect=lambda stack: MCPRetriever(stack, server)),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as caught,
        ):
            agent.main()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("MCP retrieval discovery failed (tool_missing)", stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")
        generator.decide.assert_not_called()

    def test_protocol_failures_skip_synthesis(self):
        for mode, phase, category in (
            ("missing", "discovery", "tool_missing"),
            ("malformed", "call", "invalid_response"),
            ("exit", "call", "connection_or_timeout"),
        ):
            with self.subTest(mode=mode), ExitStack() as stack:
                retriever = MCPRetriever(stack, self._server(mode), timeout=20)
                generator = Mock()
                with self.assertRaises(MCPRetrievalError) as caught:
                    agent.investigate("Any evidence?", generator=generator, mcp_retriever=retriever)
                self.assertEqual((caught.exception.phase, caught.exception.category), (phase, category))
                generator.decide.assert_not_called()


if __name__ == "__main__":
    fixture(sys.argv[1]).run(transport="stdio")
