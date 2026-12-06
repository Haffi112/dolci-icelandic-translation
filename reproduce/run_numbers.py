#!/usr/bin/env python3
"""The run: selection (Table 1), outcomes (Section 6, Table 5, Appendix B), cost (Section 7.2), node-hours (Section 5).

    python3 reproduce/run_numbers.py [--data data] [--out outputs]

Reads only small files of the dataset: inputs/manifest.json (written when the run's input was built),
stats.json and checks/ (written when the package was assembled, and by the scans in checks/), and
logs/jobs.txt (one line per Slurm job start and end). The scripts that wrote them are archived in the
dataset's code/dolci_code.tgz and checks/. Seconds.
"""
import csv, json, re
from collections import Counter
from datetime import datetime

from common import args, need, num, write

DOMAINS = ["Chat", "Coding", "Math", "Other", "Precise IF", "Reasoning", "Safety", "Science", "Tool Use"]
FAILED = ("api_error", "bad_structure", "truncated")


def tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [row for row in csv.reader(f, delimiter="\t") if row]


def selection(d, v):
    m = json.loads(need(d / "inputs" / "manifest.json").read_text())
    dr = m["dropped"]
    v["selection.translated_without_tool_use"] = m["rows"]
    v["selection.tool_use"] = dr["tool_use_later"]
    v["selection.translated"] = m["rows"] + dr["tool_use_later"]
    v["selection.duplicate_first_prompt"] = dr["duplicate_prompt"]
    v["selection.not_english"] = dr["not_english"]
    v["selection.multilingual"] = dr["domain Multilingual"]
    v["selection.extraction_tasks"] = dr["extraction_task"]
    v["selection.roles"] = dr["roles"]
    v["selection.identity"] = dr["domain Hardcoded Data"]
    v["selection.dolci_total"] = sum(dr.values()) + m["rows"]  # tool use is in "dropped" and added back


def outcomes(d, v):
    s = json.loads(need(d / "stats.json").read_text())
    a = s["auto"]
    for dom in DOMAINS:
        c = a["by_domain"][dom]
        v[f"status.{dom}.ok"] = c.get("ok", 0)
        v[f"status.{dom}.flag"] = c.get("prompt_leak", 0)
        v[f"status.{dom}.skip"] = c.get("skip", 0)
        v[f"status.{dom}.refused"] = c.get("rejected", 0)
        v[f"status.{dom}.failed"] = sum(c.get(k, 0) for k in FAILED)
    st = a["status"]
    v["status.all.ok"] = st["ok"]
    v["status.all.flag"] = st["prompt_leak"]
    v["status.all.skip"] = st["skip"]
    v["status.all.refused"] = st["rejected"]
    v["status.all.failed"] = sum(st.get(k, 0) for k in FAILED)
    v["status.all.ok_pct"] = num(100 * st["ok"] / a["rows"])
    v["status.all.failed_pct"] = num(100 * v["status.all.failed"] / a["rows"])
    v["status.missing_or_flagged"] = a["rows"] - st["ok"]

    # failures: too long for the 16,384-token cap (checks/too_long_auto.tsv) and wrong turns
    too_long = tsv(need(d / "checks" / "too_long_auto.tsv"))
    v["failed.too_long"] = len(too_long)
    long_bad = sum(1 for r in too_long if r[2] == "bad_structure")
    v["failed.wrong_turns"] = st["bad_structure"] - long_bad

    ro = json.loads(need(d / "checks" / "retry_outcome.log").read_text())
    ra, rp = ro["auto"], ro["plain"]
    v["failed.wrong_turns_not_reached"] = ra["not_reached_package_status"]["bad_structure"]
    v["retry.rows"] = ra["input"] + rp["input"]
    v["retry.reached"] = ra["reached"] + rp["reached"]
    v["retry.tokens_over_estimate"] = num(ra["actual_completion_reached"] / ra["est_tokens_reached"])
    v["retry.prompt_text_fixed"] = ra["flagged_reached"]["ok"]
    rt = a["retry"]
    v["retry.timeouts_now_ok"] = rt["api_error -> ok"]
    v["retry.timeouts_that_fit"] = sum(n for k, n in rt.items() if k.startswith("api_error ->"))

    # prompt text in a translated turn (checks/wide_main.tsv: one line per case, kind in the last column)
    wide = tsv(need(d / "checks" / "wide_main.tsv"))
    kinds = Counter(r[-1].split("+")[-1] for r in wide)
    v["prompt_text.cases"] = len(wide)
    v["prompt_text.repair_message"] = kinds["repair"]
    v["prompt_text.glossary"] = kinds["glossary"]

    p = s["plain"]
    v["plain.ok"] = p["status"]["ok"]
    v["plain.end_marker_cut"] = p["end_marker_cut"]
    v["plain.end_marker_cut_pct"] = num(100 * p["end_marker_cut"] / p["rows"])

    # tool use check of 4 Nov (verify_tooluse.py of the run's code, over the first 44 parts; last line of its log)
    last = [l for l in need(d / "checks" / "tooluse_4nov" / "run_4nov.log").read_text().splitlines() if l.startswith("{")][-1]
    t = json.loads(last)
    v["tooluse_check.ok"] = t["ok"]
    v["tooluse_check.intact"] = t["intact"]
    v["tooluse_check.problem"] = t["problem"]


def cost(d, v):
    p = json.loads(need(d / "checks" / "summary.json").read_text())["paired"]["ALL"]
    mp, pp = p["main_per_row"], p["plain_per_row"]
    v["cost.both_ok"] = p["both_ok"]
    v["cost.prompt_glossary"] = mp["prompt"]
    v["cost.prompt_plain"] = pp["prompt"]
    v["cost.prompt_ratio"] = num(mp["prompt"] / pp["prompt"])
    v["cost.visible_glossary"] = mp["completion"] - mp["reasoning"]
    v["cost.visible_plain"] = pp["completion"] - pp["reasoning"]
    v["cost.reasoning_glossary"] = mp["reasoning"]
    v["cost.reasoning_plain"] = pp["reasoning"]
    v["cost.plain_reasons_more_pct"] = num(100 * (pp["reasoning"] / mp["reasoning"] - 1))
    v["cost.glossary_reasons_less_pct"] = num(100 * (1 - mp["reasoning"] / pp["reasoning"]))
    v["cost.failed_plain_pct"] = num(100 * p["failed_plain"] / p["pairs"])
    v["cost.failed_glossary_pct"] = num(100 * p["failed_main"] / p["pairs"])


def node_hours(d, v):
    """Node-hours from logs/jobs.txt: 4 nodes x (end line - start line) per job. The paper used
    Slurm's elapsed times, which differ from these by seconds per job."""
    fmt = "%a %b %d %H:%M:%S CET %Y"
    start, end, task = {}, {}, {}
    for line in need(d / "logs" / "jobs.txt").read_text().splitlines():
        m = re.match(r"job (\d+) tasks=(\S+) nodes=\S+ start=(.+?) end=", line)
        if m:
            task[m[1]], start[m[1]] = m[2], datetime.strptime(m[3], fmt)
        m = re.match(r"job (\d+) done (.+?) rc=", line)
        if m:
            end[m[1]] = datetime.strptime(m[2], fmt)
    nh = Counter()
    for j, t in task.items():
        if j in end:  # the validation job and the cancelled first plain job have no end line
            kind = "plain" if t == "dolci_plain" else "retry" if t == "retry" else "main"
            nh[kind] += 4 * (end[j] - start[j]).total_seconds() / 3600
    for k in ("main", "plain", "retry"):
        v[f"node_hours.{k}"] = num(nh[k])
    v["node_hours.total"] = num(sum(nh.values()))
    v["node_hours.gpu_hours"] = num(4 * sum(nh.values()))


def main():
    a = args(__doc__)
    v = {}
    selection(a.data, v)
    outcomes(a.data, v)
    cost(a.data, v)
    node_hours(a.data, v)
    write(a.out, "run", v)


if __name__ == "__main__":
    main()
