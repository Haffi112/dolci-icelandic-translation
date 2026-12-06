#!/usr/bin/env python3
"""Run LLM judges on translation pairs through OpenRouter, both orders of every pair.

    python3 judge/run_pilot.py --pool judge/data/pool.jsonl --out judge/runs/pilot_j1 \
        --n-real 100 --n-null 20 --budget 9.6 [--smoke 3] [--mode sync|batch] [--spent-elsewhere 0.35]

Selection: per-domain quotas over the `real` items, proportional to the domain's share of the
non-Tool-Use translations (with a floor), each domain filled in `order_key` order; `null` items
are the first --n-null by `order_key`. Every (item, judge, order) is one call; results go to
results.jsonl, which a rerun resumes. The run stops starting calls once the cost OpenRouter
reports, plus an allowance for calls in flight, reaches the budget.
"""
import argparse, hashlib, json, re, sys, threading, time, urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import openrouter as orr  # noqa: E402
import prompt as P  # noqa: E402
import prompt_j2 as P2  # noqa: E402
import prompt_j3 as P3  # noqa: E402
import prompt_mqm as M1  # noqa: E402

JUDGES = {
    "haiku-low": ("anthropic/claude-haiku-5.5", "low"),
    "haiku-high": ("anthropic/claude-haiku-5.5", "high"),
    "sonnet-low": ("anthropic/claude-sonnet-5.5", "low"),
    "opus-low": ("anthropic/claude-opus-5.5", "low"),
    "opus-low-j2": ("anthropic/claude-opus-5.5", "low"),  # prompt j2: with the term list
    "opus-low-j3": ("anthropic/claude-opus-5.5", "low"),  # prompt j3: j2, English in quotes also fine
    "fable-low": ("anthropic/claude-fable-5.2", "low"),
    "opus-low-m1": ("anthropic/claude-opus-5.5", "low"),  # prompt m1: error spans, scores, per-dimension preferences
    "opus-medium-m1": ("anthropic/claude-opus-5.5", "medium"),
}
# non-Tool-Use translations in the main run, by domain (paper Table 2)
DOMAIN_SIZE = {"Chat": 248094, "Coding": 328311, "Math": 256177, "Other": 124906, "Precise IF": 126165,
               "Reasoning": 115679, "Safety": 80949, "Science": 9035}


def select(pool, n_real, n_null, floor=4):
    real = sorted((r for r in pool if r["kind"] == "real"), key=lambda r: r["order_key"])
    null = sorted((r for r in pool if r["kind"] == "null"), key=lambda r: r["order_key"])
    tot = sum(DOMAIN_SIZE.values())
    quota = {d: max(floor, round(n_real * s / tot)) for d, s in DOMAIN_SIZE.items()}
    while sum(quota.values()) > n_real:  # trim the largest quotas back to n_real
        d = max(quota, key=lambda k: quota[k] - floor)
        quota[d] -= 1
    picked, have = [], Counter()
    for r in real:
        if have[r["domain"]] < quota.get(r["domain"], 0):
            picked.append(r)
            have[r["domain"]] += 1
    return picked + null[:n_null], quota


def jobs_for(items, judges):
    for it in items:
        for j in judges:
            for order in ("xy", "yx"):
                yield it, j, order


PROMPT = {"opus-low-j2": P2, "opus-low-j3": P3, "opus-low-m1": M1, "opus-medium-m1": M1}  # others: prompt j1
WITH_LOOKUP = (P2, P3, M1)  # prompts that show the term list


def prompt_of(j):
    return PROMPT.get(j, P)


def make_body(it, j, order):
    model, effort = JUDGES[j]
    a, b = (it["x"], it["y"]) if order == "xy" else (it["y"], it["x"])
    if prompt_of(j) in WITH_LOOKUP:
        return prompt_of(j).body(model, effort, it["en"], a, b, it.get("lookup"))
    return P.body(model, effort, it["en"], a, b)


def record(it, j, order, resp=None, latency=None, error=None, batch=False):
    model, effort = JUDGES[j]
    arms = it["arms"] if order == "xy" else it["arms"][::-1]
    rec = {"cid": f"{it['item']}|{j}|{order}", "item": it["item"], "kind": it["kind"], "domain": it["domain"],
           "judge": j, "model": model, "effort": effort, "order": order, "a_arm": arms[0], "b_arm": arms[1],
           "prompt_version": prompt_of(j).VERSION, "batch": batch, "latency_s": latency}
    if error:
        rec.update(status="error", error=error[:500])
        return rec
    ch = (resp.get("choices") or [{}])[0]
    content = (ch.get("message") or {}).get("content") or ""
    rec["finish_reason"] = ch.get("finish_reason") or ch.get("native_finish_reason")
    rec["usage"] = orr.usage_of(resp, model, batch)
    rec["provider"] = resp.get("provider")
    v = prompt_of(j).parse(content)
    if v is None:
        rec["status"] = "refusal" if rec["finish_reason"] in ("refusal", "content_filter") else "parse_fail"
        rec["content"] = content[:2000]
    else:
        rec["status"] = "ok"
        rec["verdict"] = v
    return rec


def done_cids(path):
    if not path.exists():
        return set(), 0.0
    cids, cost = set(), 0.0
    for line in path.open():
        r = json.loads(line)
        cost += (r.get("usage") or {}).get("cost") or 0.0
        if r["status"] in ("ok", "refusal", "parse_fail"):
            cids.add(r["cid"])
    return cids, cost


def run_sync(todo, out, budget, spent, workers, est_per_call):
    lock = threading.Lock()
    state = {"spent": spent, "inflight": 0.0, "n": 0, "stopped": False}

    def one(it, j, order):
        with lock:
            if state["spent"] + state["inflight"] + est_per_call[j] > budget:
                state["stopped"] = True
                return None
            state["inflight"] += est_per_call[j]
        try:
            resp, lat = orr.chat(make_body(it, j, order))
            rec = record(it, j, order, resp, lat)
        except RuntimeError as e:
            rec = record(it, j, order, error=str(e))
        with lock:
            state["inflight"] -= est_per_call[j]
            state["spent"] += (rec.get("usage") or {}).get("cost") or 0.0
            state["n"] += 1
            with out.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if state["n"] % 25 == 0:
                print(f"{state['n']} calls, ${state['spent']:.3f}", flush=True)
        return rec

    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, *t) for t in todo]
        for f in as_completed(futs):
            f.result()
    return state


def custom_id(cid):
    """The batch API allows only [A-Za-z0-9_-] in custom_id."""
    return hashlib.blake2b(cid.encode(), digest_size=8).hexdigest()


def predict(it, j, ratio=0.4921, out_tok=None):
    """Predicted cost of one call, from the smoke test: 0.492 prompt tokens per character and the
    judge's mean output (x1.15). Batch calls cost half."""
    out_tok = out_tok or {"haiku-low": 183, "haiku-high": 1259, "sonnet-low": 236, "opus-low": 178, "fable-low": 196,
                          "opus-low-j2": 230, "opus-low-j3": 230, "opus-low-m1": 715, "opus-medium-m1": 1459}
    if prompt_of(j) is M1:  # measured in runs/smoke_m1: 0.520 tokens per character; output grows with the prompt
        tin = 0.520 * (len(M1.SYSTEM) + len(M1.user_message(it["en"], it["x"], it["y"], it.get("lookup"))))
        pin, pout = orr.PRICE[JUDGES[j][0]]
        return tin * pin + out_tok[j] * (0.5 + 0.5 * tin / 5906) * pout
    if prompt_of(j) in WITH_LOOKUP:
        tin = ratio * (len(prompt_of(j).SYSTEM) + len(P2.user_message(it["en"], it["x"], it["y"], it.get("lookup"))))
    else:
        tin = ratio * (len(P.SYSTEM) + len(P.user_message(it["en"], it["x"], it["y"])))
    pin, pout = orr.PRICE[JUDGES[j][0]]
    return tin * pin + out_tok[j] * pout


PREFLIGHT_RE = re.compile(r"Preflight failed for batch request '([A-Za-z0-9_-]+)'")


def run_batch(todo, out, budget, spent, poll_s=30, chunk=252, max_resubmits=200):
    """Batches of at most `chunk` requests per judge. Batch ids go to batches.json at once, so a
    rerun polls them instead of submitting again. Stops before submitting if the predicted cost
    would pass the budget.

    OpenRouter screens Anthropic batch requests before sending them, and one flagged request
    fails its whole batch (no charge; seen 5 Dec 2026 for "self-harm/intent"). Such a batch is
    resubmitted at once without the flagged item's calls, and the item goes to excluded.json."""
    bfile, xfile = out.parent / "batches.json", out.parent / "excluded.json"
    state = json.loads(bfile.read_text()) if bfile.exists() else {}
    excluded = json.loads(xfile.read_text()) if xfile.exists() else {}
    items = {it["item"]: it for it, _, _ in todo}

    def submit(j, calls):
        cmap, reqs = {}, []
        for it, jj, order in calls:
            cid = f"{it['item']}|{jj}|{order}"
            h = custom_id(cid)
            cmap[h] = cid
            b = make_body(it, jj, order)
            b.pop("model")
            b.pop("provider", None)  # a batch goes to one provider (Anthropic)
            reqs.append((h, b))
        r = orr.batch_submit(JUDGES[j][0], reqs)
        state[r["id"]] = {"judge": j, "n": len(reqs), "map": cmap, "collected": False,
                          "predicted": sum(predict(it, jj) * 0.5 for it, jj, _ in calls)}
        bfile.write_text(json.dumps(state))
        return r["id"]

    def try_submit(queue):
        """Submit queued calls in single-judge chunks. OpenRouter holds each request's worst case
        (max_tokens) from the account's credits until its batch ends, so a 402 means the credits
        are held by running batches: stop and try again when one of them ends."""
        while queue:
            j = queue[0][1]
            calls = [t for t in queue[:chunk] if t[1] == j]
            try:
                submit(j, calls)
            except urllib.error.HTTPError as e:
                if e.code != 402:
                    raise
                print(f"{time.strftime('%H:%M')} 402 Payment Required: {len(queue)} requests wait for credits held by running batches", flush=True)
                return False
            del queue[:len(calls)]
            print(f"{time.strftime('%H:%M')} submitted {j}: {len(calls)} requests; {len(queue)} still queued", flush=True)
        return True

    inflight = {c for v in state.values() if not v.get("collected") for c in v["map"].values()}
    inflight_pred = sum(v["predicted"] for v in state.values() if not v.get("collected"))
    todo = [t for t in todo if t[0]["item"] not in excluded and f"{t[0]['item']}|{t[1]}|{t[2]}" not in inflight]
    need = sum(predict(it, j) * 0.5 for it, j, _ in todo)
    if todo and spent + inflight_pred + need > budget:
        raise SystemExit(f"predicted ${need:.2f} on top of ${spent:.2f} spent and ${inflight_pred:.2f} running passes "
                         f"the budget ${budget:.2f}; select fewer items")
    queue = sorted(todo, key=lambda t: t[1])
    try_submit(queue)
    resubmits, idle_tries = 0, 0
    while True:
        pending = {k: v for k, v in state.items() if not v.get("collected")}
        if not pending and not queue:
            break
        if not pending:  # nothing running holds credits, yet the account refused: wait, then give up
            idle_tries += 1
            if idle_tries > 12:
                raise SystemExit(f"{len(queue)} requests not submitted: the account has too few credits")
            time.sleep(600)
            try_submit(queue)
            continue
        freed = False
        for bid, meta in pending.items():
            try:
                b = orr.batch_get(bid)
            except Exception as e:  # a new batch can 404 for a short while; outages pass
                continue
            if b["status"] not in ("completed", "failed", "expired", "cancelled"):
                continue
            res = orr.batch_results(bid) if b["status"] == "completed" else []
            n_cost = 0.0
            with out.open("a") as f:
                for x in res:
                    cid = meta["map"].get(x.get("custom_id"))
                    if cid is None:
                        continue
                    item, j, order = cid.split("|")
                    it = items.get(item)
                    if it is None:
                        continue
                    resp = x.get("response")
                    if isinstance(resp, dict) and "body" in resp and "choices" not in resp:
                        resp = resp["body"]
                    if resp and resp.get("choices"):
                        rec = record(it, j, order, resp, None, batch=True)
                    else:
                        rec = record(it, j, order, error=json.dumps(x.get("error") or x)[:500], batch=True)
                    n_cost += (rec.get("usage") or {}).get("cost") or 0.0
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            meta.update(collected=True, status=b["status"], usage=b.get("usage"), cost_from_results=n_cost,
                        counts=b.get("request_counts"), error=b.get("error"))
            state[bid] = meta
            bfile.write_text(json.dumps(state))
            err = (b.get("error") or {}).get("message", "")
            m = PREFLIGHT_RE.search(err)
            if b["status"] == "failed" and m and m.group(1) in meta["map"] and resubmits < max_resubmits:
                bad = meta["map"][m.group(1)].split("|")[0]
                excluded[bad] = err[:300]
                xfile.write_text(json.dumps(excluded, indent=1))
                rest = [(items[c.split("|")[0]], c.split("|")[1], c.split("|")[2]) for c in meta["map"].values()
                        if c.split("|")[0] not in excluded]
                resubmits += 1
                if rest:
                    queue[:0] = rest
                    print(f"preflight flagged {bad}; excluded; {len(rest)} requests queued again", flush=True)
                    try_submit(queue)
                continue
            freed = True
            print(f"{time.strftime('%H:%M')} collected {meta['judge']} {bid}: {b['status']}, {len(res)} results, ${n_cost:.3f} "
                  f"(predicted ${meta['predicted']:.3f}); batch cost {(b.get('usage') or {}).get('cost')}"
                  + (f"; error {err[:200]}" if err else ""), flush=True)
        if freed and queue:
            try_submit(queue)
        if any(not v.get("collected") for v in state.values()):
            time.sleep(poll_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-real", type=int, default=150)
    ap.add_argument("--n-null", type=int, default=30)
    ap.add_argument("--judges", default=",".join(JUDGES))
    ap.add_argument("--budget", type=float, default=10.0, help="USD, for everything in --out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", type=int, default=0, help="only this many real items")
    ap.add_argument("--dry", action="store_true", help="print the selection and the cost estimate only")
    ap.add_argument("--mode", choices=["sync", "batch"], default="sync")
    ap.add_argument("--all-real", action="store_true", help="every real item in the pool (no quotas)")
    ap.add_argument("--lookup", help="stored lookups by id (judge/data/lookup_pilot.json), for prompt j2")
    ap.add_argument("--items-from", help="a run's selection.json: judge exactly those items")
    ap.add_argument("--per-domain", type=int, default=0,
                    help="equal allocation: the first n real items of each domain by order_key (pool_strat.jsonl), plus --n-null")
    ap.add_argument("--spent-elsewhere", type=float, default=0.0, help="USD already spent from this budget in other folders")
    a = ap.parse_args()

    pool = [json.loads(l) for l in open(a.pool, encoding="utf-8")]
    if a.lookup:
        lk = json.load(open(a.lookup, encoding="utf-8"))
        for r in pool:
            r["lookup"] = lk.get(r["id"])
    items, quota = select(pool, a.n_real, a.n_null)
    if a.all_real:
        nulls = [it for it in items if it["kind"] == "null"]
        items = sorted((r for r in pool if r["kind"] == "real"), key=lambda r: r["order_key"]) + nulls
        quota = "all real items"
    if a.per_domain:
        have, items = Counter(), []
        for r in sorted(pool, key=lambda r: (r["kind"], r["order_key"])):
            key = r["domain"] if r["kind"] == "real" else "null"
            if have[key] < (a.per_domain if r["kind"] == "real" else a.n_null):
                items.append(r)
                have[key] += 1
        quota = dict(have)
    if a.items_from:
        want = json.load(open(a.items_from))["items"]
        byid = {r["item"]: r for r in pool}
        items = [byid[i] for i in want]
        quota = f"items of {a.items_from}"
    if a.smoke:
        items = [it for it in items if it["kind"] == "real"][: a.smoke]
    judges = a.judges.split(",")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = out / "results.jsonl"
    (out / "selection.json").write_text(json.dumps(
        {"items": [it["item"] for it in items], "quota": quota, "judges": {j: JUDGES[j] for j in judges},
         "prompt_version": sorted({prompt_of(j).VERSION for j in judges}), "pool": a.pool,
         "lookup": a.lookup}, indent=1))

    # cost per call from earlier results in this folder, else a rough guess from the prompt size
    done, spent = done_cids(res)
    spent += a.spent_elsewhere
    prev = [json.loads(l) for l in res.open()] if res.exists() else []
    est = {}
    for j in judges:
        c = [r["usage"]["cost"] for r in prev if r["judge"] == j and r.get("usage")]
        if c:
            est[j] = 1.3 * sum(c) / len(c)
        else:
            chars = sum(len(P.user_message(it["en"], it["x"], it["y"])) for it in items) / max(1, len(items))
            pin, pout = orr.PRICE[JUDGES[j][0]]
            est[j] = (chars / 3 + 600) * pin + (1500 if JUDGES[j][1] == "high" else 800) * pout
    todo = [t for t in jobs_for(items, judges) if f"{t[0]['item']}|{t[1]}|{t[2]}" not in done]
    print(f"{len(items)} items ({Counter(it['kind'] for it in items)}), {len(judges)} judges, "
          f"{len(todo)} calls to make; spent so far ${spent:.3f}")
    print("quota:", quota)
    pred = sum(predict(it, j) * (0.5 if a.mode == "batch" else 1) for it, j, _ in todo)
    print(f"predicted from smoke-test token counts ({a.mode}): ${pred:.2f}; with spent: ${spent + pred:.2f} of ${a.budget:.2f}")
    if a.dry:
        return
    t0 = time.time()
    if a.mode == "batch":
        run_batch(todo, res, a.budget, spent)
        print(f"done in {time.time() - t0:.0f} s; spent in this folder now ${done_cids(res)[1]:.3f}")
        return
    st = run_sync(todo, res, a.budget, spent, a.workers, est)
    print(f"done in {time.time() - t0:.0f} s: {st['n']} calls, ${st['spent']:.3f} spent"
          + ("; STOPPED at the budget" if st["stopped"] else ""))


if __name__ == "__main__":
    main()
