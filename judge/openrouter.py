"""OpenRouter calls for the judge: chat completions and the batch API. Standard library only.

The key is read from OPENROUTER_API_KEY, or from .env at the repository root. No identifying headers are sent.
"""
import json, os, random, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

BASE = "https://openrouter.ai/api/v1"
TRANSIENT = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}

# USD per token, from https://openrouter.ai/api/v1/models on 5 Dec 2026. The batch API bills exactly half
# (test batch, 5 Dec: $0.0011887 for 18,804 + 994 Haiku tokens); its per-request results carry no cost.
PRICE = {
    "anthropic/claude-haiku-5.5": (0.10e-6, 0.50e-6),
    "anthropic/claude-sonnet-5.5": (2e-6, 10e-6),
    "anthropic/claude-opus-5.5": (4e-6, 20e-6),
    "anthropic/claude-fable-5.2": (8e-6, 40e-6),
}


def key():
    k = os.environ.get("OPENROUTER_API_KEY")
    if k:
        return k
    env = Path(__file__).resolve().parents[1] / ".env"
    for line in env.read_text().splitlines():
        name, _, v = line.partition("=")
        if name.strip() == "OPENROUTER_API_KEY":
            return v.strip().strip('"').strip("'")
    raise SystemExit("OPENROUTER_API_KEY not set and not in .env at the repository root")


def _req(method, path, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key()}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(body, tries=4, timeout=600):
    """-> (response dict, latency s). Retries transient errors; raises RuntimeError otherwise."""
    last = None
    for attempt in range(tries):
        t0 = time.time()
        try:
            out = _req("POST", "/chat/completions", body, timeout)
            if "error" in out and not out.get("choices"):
                code = (out["error"] or {}).get("code")
                last = f"in-body error {code}: {str(out['error'].get('message', ''))[:300]}"
                if code in TRANSIENT or code is None:
                    time.sleep(2 ** attempt + random.random())
                    continue
                raise RuntimeError(last)
            return out, time.time() - t0
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode(errors='replace')[:400]}"
            if e.code not in TRANSIENT:
                raise RuntimeError(last) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(min(30, 2 ** attempt * 2) + random.random())
    raise RuntimeError(f"gave up after {tries} tries: {last}")


def usage_of(resp, model, batch=False):
    u = resp.get("usage") or {}
    det = u.get("completion_tokens_details") or {}
    pin, pout = PRICE.get(model, (0, 0))
    est = (u.get("prompt_tokens", 0) * pin + u.get("completion_tokens", 0) * pout) * (0.5 if batch else 1.0)
    return {"prompt": u.get("prompt_tokens", 0), "completion": u.get("completion_tokens", 0),
            "reasoning": det.get("reasoning_tokens", 0),
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "cost": u.get("cost") if u.get("cost") is not None else est, "cost_est": est,
            "cost_reported": u.get("cost") is not None}


# batch API (https://openrouter.ai/docs/batch-quickstart): one model per batch, `requests` last
def batch_submit(model, requests):
    body = {"endpoint": "/v1/chat/completions", "model": model, "completion_window": "24h",
            "requests": [{"custom_id": cid, "body": b} for cid, b in requests]}
    for attempt in range(10):  # 429: too many batches in progress
        try:
            return _req("POST", "/batches", body, timeout=300)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 9:
                raise
            time.sleep(60)


def batch_get(bid):
    return _req("GET", f"/batches/{bid}")


def batch_results(bid):
    out, cursor = [], None
    while True:
        q = f"/batches/{bid}/results?limit=1000" + (f"&cursor={urllib.parse.quote(cursor)}" if cursor else "")
        page = _req("GET", q, timeout=300)
        out += page.get("data") or page.get("results") or []
        cursor = page.get("next_cursor") or page.get("cursor")
        if not cursor or not page.get("has_more", bool(cursor)):
            return out
