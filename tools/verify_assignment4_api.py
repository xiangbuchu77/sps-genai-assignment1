"""Verify actual Docker HTTP inference and save Assignment 4 evidence.

Reproducibility is checked between requests handled by the same container.
Floating-point equality with a host run or a different CPU runtime is not assumed.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def verify(container, base_url):
    report_path = ROOT / "models/advanced_api_verification.json"
    # A failed run must not leave a previous success report looking current.
    report_path.write_text(json.dumps({"status": "running", "container": container,
        "base_url": base_url, "started_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")
    state = None
    for _ in range(120):
        state = json.loads(subprocess.check_output(["docker", "inspect", container]))[0]
        if not state["State"]["Running"]:
            raise RuntimeError("Container stopped before becoming ready.")
        if state["State"].get("Health", {}).get("Status") == "healthy":
            break
        time.sleep(1)
    else:
        raise RuntimeError("Container did not become healthy.")
    assert state["Mounts"] == [], "Checkpoints must be embedded in the image, without host mounts."

    checks = []

    def request(method, path, payload=None, expected=200, content_type="application/json"):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(base_url + path, data=data, method=method,
                                     headers={"Content-Type": content_type})
        started = time.perf_counter()
        try:
            response = urllib.request.urlopen(req, timeout=300)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            body = response.read()
            assert response.status == expected, (path, response.status, body[:300])
            checks.append({"method": method, "path": path, "payload": payload,
                           "expected_status": expected, "actual_status": response.status,
                           "seconds": round(time.perf_counter() - started, 4)})
            return body, {name.lower(): value for name, value in response.headers.items()}

    body, _ = request("GET", "/")
    assert json.loads(body) == {"Hello": "World"}
    request("GET", "/docs")
    body, _ = request("GET", "/openapi.json")
    required = {"/", "/generate", "/embedding", "/classify", "/generate-image",
                "/generate-diffusion", "/generate-energy"}
    assert required.issubset(json.loads(body)["paths"])
    body, _ = request("POST", "/generate", {"start_word": "the", "length": 8})
    assert json.loads(body)["generated_text"].split()[0] == "the"
    body, _ = request("POST", "/embedding", {"word": "apple"})
    embedding = json.loads(body)
    assert embedding["dimensions"] == len(embedding["embedding"]) == 300
    body, _ = request("POST", "/generate-image", {"num_samples": 1, "seed": 42})
    with Image.open(BytesIO(body)) as image:
        assert image.mode == "L" and image.size == (28, 28)

    source = (ROOT / "examples/cifar10_test_0000.png").read_bytes()
    boundary = "assignment4verificationboundary"
    content = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="test.png"\r\n'
               'Content-Type: image/png\r\n\r\n').encode() + source + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(base_url + "/classify", data=content,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=30) as response:
        classification = json.loads(response.read())
        assert response.status == 200 and len(classification["probabilities"]) == 10
    checks.append({"method": "POST", "path": "/classify", "expected_status": 200, "actual_status": 200})

    # Read metadata and hashes inside the exact image tested by HTTP.
    inspect_code = """import hashlib,json,pathlib,torch
result={}
for name in ['diffusion','energy']:
 p=pathlib.Path('/code/models/cifar10_'+name+'.pt')
 c=torch.load(p,map_location='cpu',weights_only=True)
 result[name]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
               **{k:c[k] for k in ['model_type','dataset','epoch','train_count','model_config','training_config']}}
print(json.dumps(result))
"""
    checkpoints = json.loads(subprocess.check_output(["docker", "exec", container, "python", "-c", inspect_code]))
    generations = {}
    for model_type in ("diffusion", "energy"):
        path = f"/generate-{model_type}"
        payload = {"num_samples": 16, "seed": 42, "steps": 50 if model_type == "diffusion" else 512}
        png, headers = request("POST", path, payload)
        assert headers["content-type"] == "image/png"
        metadata = checkpoints[model_type]
        for name, expected in {
            "x-model-type": model_type, "x-dataset": "CIFAR-10", "x-model-epoch": str(metadata["epoch"]),
            "x-train-count": str(metadata["train_count"]), "x-num-samples": "16", "x-seed": "42",
            "x-sampling-steps": str(payload["steps"]), "x-image-size": "32x32",
        }.items():
            assert headers[name] == expected, (name, headers.get(name), expected)
        if model_type == "energy":
            config = metadata["model_config"]
            assert headers["x-sampling-jitter"] == str(config.get("sampling_jitter", 0))
            assert headers["x-energy-architecture"] == config.get("architecture", "strided")
        with Image.open(BytesIO(png)) as image:
            assert image.mode == "RGB" and image.size == (138, 138)
        duplicate, _ = request("POST", path, payload)
        assert png == duplicate, f"Same-seed HTTP sampling was not deterministic for {model_type}."
        single, _ = request("POST", path, {"num_samples": 1, "seed": 43, "steps": 1})
        with Image.open(BytesIO(single)) as image:
            assert image.mode == "RGB" and image.size == (32, 32)
        excessive_steps = 101 if model_type == "diffusion" else 1001
        for invalid in [
            {"num_samples": 0}, {"num_samples": 17}, {"num_samples": True}, {"num_samples": "4"},
            {"num_samples": 1.5}, {"seed": -1}, {"seed": 2**32}, {"seed": True}, {"seed": "42"},
            {"steps": 0}, {"steps": excessive_steps}, {"steps": True}, {"steps": 2.5}, {"steps": "4"},
        ]:
            request("POST", path, invalid, expected=422)
        local_sha = hashlib.sha256((ROOT / f"models/cifar10_{model_type}.pt").read_bytes()).hexdigest()
        assert local_sha == metadata["sha256"], "Docker checkpoint differs from the packaged checkpoint."
        (ROOT / "examples").mkdir(exist_ok=True)
        (ROOT / f"examples/cifar10_{model_type}_api_grid.png").write_bytes(png)
        (ROOT / f"examples/cifar10_{model_type}_request.json").write_text(json.dumps(payload, indent=2) + "\n")
        generations[model_type] = {
            "request": payload, "png_size": [138, 138], "png_mode": "RGB",
            "png_sha256": hashlib.sha256(png).hexdigest(),
            "same_seed_reproducible_within_container": True,
            "response_headers": {key: value for key, value in headers.items() if key.startswith("x-")},
            "checkpoint_matches_local_sha256": True,
            "checkpoint": metadata,
        }
    report = {
        "status": "passed", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "container": container, "base_url": base_url, "image_id": state["Image"],
        "health": state["State"]["Health"]["Status"], "host_mounts": state["Mounts"],
        "http_checks": checks, "generations": generations,
        "reproducibility_scope": "Repeated HTTP requests in this exact container; host/runtime pixel equality is not assumed.",
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--container", default="sps-genai-assignment4")
    parser.add_argument("--base-url", default="http://127.0.0.1:8764")
    args = parser.parse_args()
    verify(args.container, args.base_url.rstrip("/"))
