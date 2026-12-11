"""Expose the paper search over MCP and adapt it to the synchronous agent."""

import os
import sys
from contextlib import ExitStack, asynccontextmanager
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Annotated

from anyio import fail_after
from anyio.from_thread import start_blocking_portal
from mcp import Client, MCPError, StdioServerParameters
from mcp.server import MCPServer
from mcp.types import METHOD_NOT_FOUND, ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError


TOOL_NAME = "search_papers"
DEFAULT_LIMIT = 5
MAX_LIMIT = 20
NonemptyText = Annotated[str, StringConstraints(strict=True, min_length=1)]
SearchQuery = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1)]
SearchLimit = Annotated[int, Field(strict=True, ge=1, le=MAX_LIMIT)]


class PaperPassage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    source_id: NonemptyText
    title: NonemptyText
    page: Annotated[int, Field(ge=1)]
    text: NonemptyText


class SearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    passages: Annotated[list[PaperPassage], Field(max_length=MAX_LIMIT)]


def build_server(search):
    server = MCPServer("investigator-papers")

    @server.tool(annotations=ToolAnnotations(read_only_hint=True))
    def search_papers(query: SearchQuery, limit: SearchLimit = DEFAULT_LIMIT) -> SearchResult:
        """Find passages from the curated papers with 1-indexed physical PDF pages."""
        return SearchResult.model_validate({"passages": search(query, limit=limit)})

    return server


class MCPRetrievalError(RuntimeError):
    def __init__(self, phase: str, category: str):
        self.phase = phase
        self.category = category
        super().__init__(f"MCP retrieval {phase} failed ({category}).")


@asynccontextmanager
async def _discover(server, timeout):
    phase = "startup"
    try:
        async with Client(server, read_timeout_seconds=timeout) as client:
            phase = "discovery"
            tool = None
            cursor = None
            seen_cursors = set()
            with fail_after(timeout):
                while True:
                    try:
                        listing = await client.list_tools(cursor=cursor)
                    except MCPError as exc:
                        if exc.code == METHOD_NOT_FOUND:
                            break
                        raise
                    tool = next((tool for tool in listing.tools if tool.name == TOOL_NAME), None)
                    cursor = listing.next_cursor
                    if tool is not None or cursor is None:
                        break
                    if cursor in seen_cursors:
                        raise MCPRetrievalError(phase, "invalid_listing")
                    seen_cursors.add(cursor)
            if tool is None:
                raise MCPRetrievalError(phase, "tool_missing")
            arguments = tool.input_schema.get("properties", {})
            if (
                tool.input_schema.get("type") != "object"
                or set(tool.input_schema.get("required", [])) != {"query"}
                or arguments.get("query", {}).get("type") != "string"
                or arguments.get("limit", {}).get("type") != "integer"
                or (tool.output_schema or {}).get("properties", {}).get("passages", {}).get("type") != "array"
            ):
                raise MCPRetrievalError(phase, "incompatible_schema")
            phase = "shutdown"
            yield client
    except MCPRetrievalError:
        raise
    except ExceptionGroup as exc:
        # AnyIO can wrap a discovery failure while closing the subprocess.
        group = exc.subgroup(MCPRetrievalError)
        if group is not None:
            error = group.exceptions[0]
            while isinstance(error, ExceptionGroup):
                error = error.exceptions[0]
            raise error from None
        raise MCPRetrievalError(phase, "connection_or_timeout") from None
    except Exception:
        raise MCPRetrievalError(phase, "connection_or_timeout") from None


class MCPRetriever:
    """Open a single subprocess on first search and reuse it until the run ends."""

    def __init__(self, resources: ExitStack, server=None, *, timeout: float = 45):
        self.resources = resources
        self.server = server if server is not None else StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_retrieval"],
            cwd=Path(__file__).resolve().parent,
            env={key: os.environ[key] for key in (
                "HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "TRANSFORMERS_CACHE",
                "TRANSFORMERS_OFFLINE", "XDG_CACHE_HOME",
            ) if key in os.environ},
        )
        self.timeout = timeout
        self.startup_ms = None
        self.last_call_ms = None
        self.call_count = 0
        self.discovery_count = 0
        self.discovery_error = None
        self.client = None
        self.portal = None

    def _connect(self):
        started = perf_counter()
        try:
            with ExitStack() as connection:
                self.portal = connection.enter_context(start_blocking_portal())
                self.client = connection.enter_context(
                    self.portal.wrap_async_context_manager(_discover(self.server, self.timeout))
                )
                self.resources.callback(connection.pop_all().close)
                self.discovery_count += 1
        except MCPRetrievalError as exc:
            self.discovery_error = (exc.phase, exc.category)
            raise
        finally:
            self.startup_ms = round((perf_counter() - started) * 1000, 1)

    def __call__(self, query: str, *, limit: int = DEFAULT_LIMIT) -> list[dict]:
        self.last_call_ms = None
        if self.discovery_error is not None:
            raise MCPRetrievalError(*self.discovery_error)
        if self.client is None:
            self._connect()
        started = perf_counter()
        self.call_count += 1
        try:
            result = self.portal.call(partial(self.client.call_tool, TOOL_NAME, {"query": query, "limit": limit}))
        except (RuntimeError, ValidationError):
            raise MCPRetrievalError("call", "invalid_response") from None
        except Exception:
            raise MCPRetrievalError("call", "connection_or_timeout") from None
        finally:
            self.last_call_ms = round((perf_counter() - started) * 1000, 1)

        if result.is_error:
            raise MCPRetrievalError("call", "tool_error")
        try:
            passages = SearchResult.model_validate(result.structured_content).passages
            if len(passages) > limit:
                raise ValueError("Result exceeds requested limit.")
        except ValueError:
            raise MCPRetrievalError("call", "invalid_response") from None
        return [passage.model_dump() for passage in passages]


if __name__ == "__main__":
    from retrieval import search

    build_server(search).run(transport="stdio")
