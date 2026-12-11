"""Compare saved direct and MCP evaluation reports without rerunning the agent."""

import argparse
import json
from pathlib import Path
from statistics import median


def compare(direct: dict, mcp: dict) -> dict:
    if (direct["retrieval"]["mode"], mcp["retrieval"]["mode"]) != ("direct", "mcp"):
        raise ValueError("Pass the direct report first and the MCP report second.")
    if direct["generation"] != mcp["generation"]:
        raise ValueError("Both runs must use the same generation provider and model.")
    provenance = ("dataset_sha256", "corpus_sha256", "prompt_sha256")
    for key in provenance:
        if direct["provenance"][key] != mcp["provenance"][key]:
            raise ValueError(f"Runs differ in {key}.")
    direct_cases = {case["case_id"]: case for case in direct["cases"]}
    mcp_cases = {case["case_id"]: case for case in mcp["cases"]}
    if not direct_cases or direct_cases.keys() != mcp_cases.keys():
        raise ValueError("Both runs must contain the same nonempty set of case IDs.")

    rows = []
    for case_id, baseline in direct_cases.items():
        candidate = mcp_cases[case_id]
        retrieved = baseline["retrieved_passages"], candidate["retrieved_passages"]
        rows.append({
            "case_id": case_id,
            "same_ranked_passages": None if None in retrieved else retrieved[0] == retrieved[1],
            "reviewed_regression": baseline["status"] == "passed" and candidate["status"] == "failed",
            "direct": _diagnostics(baseline),
            "mcp": _diagnostics(candidate),
        })

    return {
        "run_ids": {"direct": direct["run_id"], "mcp": mcp["run_id"]},
        "generation": direct["generation"],
        "provenance": {"direct": direct["provenance"], "mcp": mcp["provenance"]},
        "retrieval": {
            "exact_match_count": sum(row["same_ranked_passages"] is True for row in rows),
            "total": len(rows),
            "mcp_startup_ms": mcp["retrieval"]["startup_ms"],
            "mcp_tool_calls": mcp["retrieval"]["tool_calls"],
            "mcp_discoveries": mcp["retrieval"]["discoveries"],
            "direct_first_retrieval_ms": direct["cases"][0]["retrieval_ms"],
            "mcp_first_search_ms": mcp["cases"][0]["mcp_call_ms"],
            "direct_warm_retrieval_median_ms": _warm_median(direct, "retrieval_ms"),
            "mcp_warm_call_median_ms": _warm_median(mcp, "mcp_call_ms"),
        },
        "review": {"direct": direct["summary"], "mcp": mcp["summary"]},
        "cases": rows,
    }


def _warm_median(report: dict, metric: str) -> float | None:
    timings = [
        case[metric] for case in report["cases"][1:]
        if case[metric] is not None and case["execution_error"] is None
    ]
    return round(median(timings), 1) if timings else None


def _diagnostics(case: dict) -> dict:
    return {
        key: case[key]
        for key in ("status", "checks", "failures", "execution_error", "trace_id", "synthesis_usage")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direct", type=Path)
    parser.add_argument("mcp", type=Path)
    args = parser.parse_args()
    try:
        result = compare(
            json.loads(args.direct.read_text(encoding="utf-8")),
            json.loads(args.mcp.read_text(encoding="utf-8")),
        )
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(f"Could not compare evaluation reports: {exc}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
