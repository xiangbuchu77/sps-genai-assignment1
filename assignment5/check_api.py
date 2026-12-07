"""Verify a running Assignment 5 container and print the observed HTTP results."""

import argparse
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def post(base_url, payload):
    request = Request(
        f"{base_url}/generate_with_llm",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=180) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        return exc.code, json.load(exc)


def check(base_url):
    with urlopen(f"{base_url}/openapi.json", timeout=15) as response:
        assert "post" in json.load(response)["paths"]["/generate_with_llm"]
    question = "What do plants need to grow?"
    request = {"start_word": question, "length": 40}
    results = {}
    for stage in ("sft", "rl"):
        status, result = post(base_url, {**request, "stage": stage})
        assert status == 200 and result["stage"] == stage and result["generated_text"].strip(), result
        results[stage] = result["generated_text"]

    assert results["rl"].startswith("- "), repr(results["rl"])
    status, default = post(base_url, request)
    assert status == 200 and default == {"stage": "rl", "generated_text": results["rl"]}, default
    for invalid in ({"start_word": " "}, {**request, "length": 0}, {**request, "stage": "invalid"}):
        status, _ = post(base_url, invalid)
        assert status == 422, (invalid, status)
    print(json.dumps({
        "endpoint": "POST /generate_with_llm",
        "decoder": "greedy",
        "request": request,
        "responses": results,
        "rl_matches_requested_format": True,
        "default_stage_matches_rl": True,
        "invalid_requests_returning_422": 3,
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="API root, for example http://127.0.0.1:8765")
    check(parser.parse_args().url.rstrip("/"))
