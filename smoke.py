"""Check a running local deployment with a fictional scenario from the API."""

import json
from urllib.request import Request, urlopen


def request(path, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request("http://127.0.0.1:8000" + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=20) as response:
        return json.load(response)


def main():
    info = request("/model/info")
    scored = request("/predict", info["example"])
    explanation = request("/explain", info["example"])
    total = explanation["baseline"] + sum(x["contribution"] for x in explanation["contributions"])
    if (info["version"] != scored["version"] or not 0 <= scored["score"] <= 1
            or abs(scored["score"] - total) > 1e-6):
        raise RuntimeError("Inconsistent prediction and explanation")
    print("Verified fictional scenario", scored)


if __name__ == "__main__":
    main()
