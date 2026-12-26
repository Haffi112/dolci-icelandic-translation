# LLM judge for the glossary and plain arms (5 Dec 2026)

**Do not rerun these to check the paper.** The judges ran on OpenRouter's batch API for about 62 US dollars,
and every call they made is in the analysis package (withdrawn, see the main README) under `judge/runs/`; `reproduce/judge_numbers.py` recomputes the
paper's numbers from those calls. This folder documents how they were made.

A pilot that has Claude models compare two Icelandic translations of the same Dolci
conversation, to choose a judge for a larger run. Budget for the pilot: about 10 USD
(user, 5 Dec 2026), on OpenRouter. The key is read from `OPENROUTER_API_KEY` or from `.env` at the repository root (not in git).

## Design

Each item is one English conversation and two Icelandic translations of it. The judge sees
the English and the two translations as A and B, and returns JSON (`prompt.py`):
errors in A and in B (`none`, `minor`, `major`), which is better in terminology (A, B, tie),
which is better overall (A, B, tie), and a one- or two-sentence reason.

- **Pairwise, with the source.** A preference between two translations is easier to give
  consistently than an absolute score, and the arms differ mostly in a few terms, which an
  absolute score would blur. The English is shown so that meaning errors count.
- **Both orders.** Every item is judged with the glossary arm as A and again as B. An item's
  score for its first arm is the mean over the two orders (win 1, tie 0.5, loss 0), so a
  judge that always picks one position scores 0.5 and the bias is measured, not hidden.
- **Ties allowed.** Many pairs differ only in wording that does not matter.
- **Blind.** The prompt does not mention a glossary, a term bank or how either translation
  was made. Role labels are the English USER/ASSISTANT in both translations.
- **Error flags.** The per-translation `major` flag gives an absolute error rate for each
  arm, which the preference alone does not.
- **Null control.** 20 (pilot) or 60 (wave 2) items pair the final plain arm with the cancelled first plain
  job (`dolci_plain_v1_noend`), whose prompt differed only in the end-of-conversation line.
  Neither should be better, so a judge's preference on these items is its noise floor. Rows
  of the first job that leaked the closing instruction are left out.
- **Sample.** Not Tool Use (its machinery is copied byte-identical), at most 6,000 English
  characters (96.6% of the other domains), not identical in the two arms (3 of 1,203 were).
  Per-domain quotas follow the domain's share of the non-Tool-Use translations.
- **Judges.** Haiku 5.5, Sonnet 5.5, Opus 5.5 and Fable 5.2, all at effort `low`, plus Haiku
  at effort `high`. At `low` none of them used reasoning tokens in the smoke test; Haiku at
  `high` used 600 to 1,400. No temperature (these models reject sampling parameters).
- **Without human labels** the judges are compared on position consistency, the null
  control, agreement with each other (Cohen's kappa) and cost. A native-labelled subset
  would later serve as the reference. The paper (Sec. 8 and Appendix C, 6 Dec) reports the
  pilot and the MQM run on the real pairs only; it leaves out the null control, which was
  built from the cancelled first plain-arm job (user, 6 Dec).

## Files

| file | what |
|---|---|
| `build_pilot.py` | builds the item pool: English from the plain arm's input parts, the arms from the final package and from the cancelled first plain job (`dolci_plain_v1_noend`) |
| `data/pool.jsonl`, `data/pool.log.json` | 1,200 glossary/plain items and 300 null items, with a random order key; counts |
| `prompt.py` | system prompt, user message, JSON schema, parser (version `j1`, blind) |
| `prompt_j2.py` | j2: j1 plus the term-bank list, the rule that a fitting list entry is the standard term, wrong-sense counts per translation, brackets acceptable |
| `prompt_j3.py` | j3: j2 plus English kept in quotation marks acceptable (the user's rule, 5 Dec) |
| `data/lookup_pilot.json` | the main run's stored lookup (`lookup.results`) for the 119 pilot items, from the package |
| `prompt_mqm.py` | m1 (user's design, 5 Dec): MQM-style error spans per translation (14 categories, minor/major/critical, exact span, fix), then a 0-100 score per translation (ESA order), then A/B/tie on accuracy, fluency, terminology, task and overall; j3's term-list rules; GEMBA-MQM weights 25/5/1 in analysis |
| `build_strat.py` | equal-allocation pool: pilot items first in each domain, then a fresh random order; term-bank lookup embedded for every item (null items too) |
| `data/pool_strat.jsonl`, `data/pool_strat.log.json` | 260 glossary/plain pairs per domain (Science included) and 130 null pairs; eligible pairs per domain (the weights) |
| `analyze_mqm.py` | m1 runs: span validity, per-arm error profile and scores, per-dimension preferences, order stability, null control, domain-reweighted figures with stratified bootstrap |
| `runs/smoke_m1/` | m1 on 3 pilot pairs x 2 orders at effort low and medium, sync ($0.544) |
| `runs/mqm_m1/` | the MQM run: Opus, m1, effort low, 130 pairs per domain + 100 null pairs from `pool_strat.jsonl`, both orders, batch (2,278 calls, $45.92); `summary.md` from `analyze_mqm.py`; `../mqm_m1.first_attempt.log` is the submission that stopped at the 402 |
| `compare_runs.py` | paired comparison of two judge settings on the same items (bootstrap intervals, flips, domains) |
| `openrouter.py` | chat completions and the batch API, standard library only, no identifying headers |
| `run_pilot.py` | selection, sync or batch runs, budget stop, resumable `results.jsonl` |
| `analyze.py` | cost, reliability, position consistency, preferences, null control, agreement |
| `runs/smoke_j1/` | 3 items x 5 judges x 2 orders, sync (30 calls, $0.343); `batch_test.json` is the 6-request batch test ($0.0012) |
| `runs/pilot_j1/` | the pilot: 99 glossary/plain and 20 null items, 5 judge settings, both orders, batch (1,190 calls, $7.95); `summary.md` |
| `runs/smoke_j2/`, `runs/smoke_j3/`, `runs/smoke_j3b/` | 2 items x 2 orders, sync: j2 ($0.073), final j3 ($0.074), an earlier j3 wording ($0.074; a first wording's results were not kept, $0.074) |
| `runs/pilot_j2/` | Opus with j2 on the 119 pilot items less the flagged one (236 calls, $2.85) |
| `runs/pilot_j3/` | Opus with j3, same items (236 calls, $2.88); `summary.md` includes Opus j1 and j2, `compare_j1_j3.md`, `compare_j2_j3.md` |
| `runs/haiku_pool_j1/` | Haiku at `high` on all 1,200 glossary/plain items and 60 null items (2,518 calls, $1.31); `excluded.json` lists the item OpenRouter's preflight flagged, `batches_failed_1.json` the batch it failed |

Each run folder has `results.jsonl` (one call per line: verdict, usage, cost; batch calls carry an
estimated cost at half price, since batch results report none), `selection.json` and, for batch
runs, `batches.json` (ids, custom-id map, the batch-level usage and cost, which are authoritative).

## Results (5 Dec 2026)

Total spend $9.60. Full write-up in `../RESULTS.md` ("LLM-judge pilot, 5 Dec 2026"). In short:
every judge that is consistent across orders prefers the plain arm (glossary score 0.26 to 0.41);
the null control sits near 0.5; Haiku at `low` is unusable (48% consistent, position-B bias), at
`high` it is as consistent as the strong judges (78% to 81%) but rejects the bank's *ílag*/*frálag*,
which Opus and Fable sometimes accept; Opus agrees best with the other strong judges.

Second pilot (user's design, $6.02, total $15.62): Opus sees the term list; brackets and English in
quotation marks are fine. The glossary arm then scores 0.555 overall and 0.654 on terminology (blind
0.404 and 0.388), Coding 0.84, Reasoning 0.88, while Chat, Other and Safety still favour the plain arm.
Opus counts a wrong-sense use of a list entry in 27% of glossary-arm translations against 5%. The
quotation-mark rule alone has no measurable effect (j2 against j3: -0.04).

MQM run (user's design, 5 to 6 Dec, $45.92): Opus with the term list annotates error spans, scores
and per-dimension preferences on 1,015 pairs (about 130 per domain) and 98 null pairs. The arms tie
overall (score 80.5 against 80.3; preference 0.524, null 0.528). The glossary arm has 90% fewer
non-standard terms (0.11 against 1.07 per translation; terminology preference 0.679) but a wrong-sense
term in 25.6% of translations against 5.0% and more unnatural wording; Science, Coding, Reasoning and
Math favour it, Chat and Safety do not. 99.6% of the 20,306 spans occur verbatim.

## Gotchas

- The batch API wants `custom_id` in `[A-Za-z0-9_-]`; ids are hashed (`custom_id()` in `run_pilot.py`).
- A batch just submitted can answer 404 for a few seconds; polling skips it.
- OpenRouter screens Anthropic batch requests: one flagged request (here "self-harm/intent") fails
  the whole batch at no charge. `run_batch()` sends batches of 252 and resubmits without the flagged
  item. Calls inside a batch that passed screening can still end with `content_filter` and no
  answer (1% to 3% of calls here); those items drop out.
- At effort `low` no model reasoned; Haiku reasons only at `high`. No sampling parameters.
- OpenRouter holds each batch request's worst case (`max_tokens` at the output price) from the
  account's credits until its batch ends, and refuses further batches with 402 when the account runs
  low. With `max_tokens` 12,000, four batches of 252 held $129 for real costs of $21. Keep
  `max_tokens` near the real need (m1: 4,000); `run_batch()` queues requests on 402 and submits them
  as running batches end. The account's balance is shared with every other key on it.
- Batch cancellation is not enabled for this account (`POST /batches/{id}/cancel` answers 403), so a
  submitted batch always runs and bills; smoke-test a prompt change before submitting.
- Rules that contradict another criterion need stating in both places: "quotes are fine" alone did not
  stop Opus from preferring the Icelandic rendering until the accuracy criterion and an explicit
  "treat it as equal" sentence said so too.

## Run

The commands that made the runs, for the record (they call the paid API; paths as in the original
working folder, where `judge/runs/` and `judge/data/` sat next to this code):

```bash
python3 judge/run_pilot.py --pool judge/data/pool.jsonl --out judge/runs/pilot_j1 \
    --n-real 100 --n-null 20 --mode batch --spent-elsewhere 0.345 --budget 9.6
python3 judge/run_pilot.py --pool judge/data/pool.jsonl --out judge/runs/haiku_pool_j1 \
    --all-real --n-null 60 --judges haiku-high --mode batch --spent-elsewhere 8.30 --budget 9.8
python3 judge/run_pilot.py --pool judge/data/pool.jsonl --out judge/runs/pilot_j3 \
    --items-from judge/runs/pilot_j1/selection.json --lookup judge/data/lookup_pilot.json \
    --judges opus-low-j3 --mode batch --spent-elsewhere 3.36 --budget 6.8
python3 judge/compare_runs.py judge/runs/pilot_j1/results.jsonl:opus-low judge/runs/pilot_j3/results.jsonl:opus-low-j3
python3 judge/run_pilot.py --pool judge/data/pool_strat.jsonl --out judge/runs/mqm_m1 \
    --per-domain 130 --n-null 100 --judges opus-low-m1 --mode batch --budget 52
python3 judge/analyze_mqm.py judge/runs/mqm_m1 --anchor judge/runs/pilot_j3/results.jsonl:opus-low-j3
python3 judge/analyze.py judge/runs/pilot_j1
```
