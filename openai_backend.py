"""Structured Responses API calls for the optional hosted model paths."""

import json
import os
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv


@contextmanager
def openai_client():
    load_dotenv(Path(__file__).with_name(".env"), override=False)
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise ValueError("Set OPENAI_API_KEY in the project .env or your shell to use OpenAI.")

    from openai import OpenAI

    with OpenAI(base_url="https://api.openai.com/v1", timeout=60, max_retries=1) as client:
        yield client


def structured_response(client, *, model, name, schema, instructions, payload):
    from openai import APIConnectionError, APIStatusError

    try:
        response = client.responses.create(
            model=model,
            instructions=instructions,
            input=json.dumps(payload, ensure_ascii=False),
            text={"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}},
            max_output_tokens=1200,
            store=False,
        )
    except APIStatusError as exc:
        raise RuntimeError(f"OpenAI request failed (HTTP {exc.status_code}).") from exc
    except APIConnectionError as exc:
        raise RuntimeError("Could not reach the OpenAI Responses API.") from exc
    if response.status != "completed" or not response.output_text:
        raise RuntimeError("OpenAI did not return a completed structured response.")
    usage = {}
    if response.usage is not None:
        usage = {"input": response.usage.input_tokens, "output": response.usage.output_tokens}
    return response.output_text, usage
