# Dolci-Instruct-SFT in Icelandic, grounded in a term bank: reproduction

This repository recomputes the numbers in the paper *Grounding the Translation of Instruction Data
in a Term Bank: 1.5 Million Icelandic Conversations* from the released dataset, on one machine.
It does not contain the translation system; see "How the translations were made" below.

- **Dataset:** <https://huggingface.co/datasets/hafsteinn/dolci-instruct-is-muse>
- **Paper:** <https://arxiv.org/abs/2612.09840> (arXiv:2612.09840; how to cite it is at the end)

## Quick start

Python 3.10 or later. The analysis uses only the standard library; `huggingface_hub` downloads the data.
The dataset is public, so no Hugging Face login is needed.

```bash
pip install -r requirements.txt
bash reproduce/all.sh            # downloads about 110 MB into data/, recomputes, compares with the paper
```

`all.sh` runs the steps below and then `reproduce/check.py`, which prints every number that differs
from the paper and writes the full comparison to `outputs/check.md`. A number matches when it is
within half a unit of its last printed digit. On a laptop the steps take about 25 seconds after the
download, and no process uses more than 200 MB of memory.

## The steps

| step | reads (from `data/`) | paper | time |
|---|---|---|---|
| `reproduce/download.py` | the dataset on Hugging Face | | about 110 MB |
| `reproduce/run_numbers.py` | `inputs/manifest.json`, `stats.json`, `checks/`, `logs/jobs.txt` | Tables 1 and 5; Sections 5, 6 and 7.2; Appendix B | seconds |
| `reproduce/pilot_numbers.py` | `pilot/`; reruns `pilot/analyze.py` and `pilot/analyze_ratings.py` | Section 4.5 | seconds |
| `reproduce/judge_numbers.py` | `judge/`; reruns `judge/analyze.py`, `judge/compare_runs.py`, `judge/analyze_mqm.py` | abstract, Section 1, Section 8, Tables 3 and 6, Appendix C | about 30 s |
| `reproduce/terms_numbers.py` | `paper_stats/` (or `outputs/paper_stats/` after the package step) | Sections 6, 7.1 and 9; Table 4 | seconds |
| `reproduce/code_numbers.py` | `harness/prompts.py`, `termbank/preferred.json` | Appendix A (byte-identical LaTeX), Section 4.1 | seconds |
| `reproduce/check.py` | `outputs/*.json`, `reproduce/expected.json` | all of the above | seconds |

The pilot and judge steps also check that the analysis scripts, run again, write exactly the
summaries that are published in the dataset.

`reproduce/expected.json` holds the paper's printed numbers. Entries whose key starts with `doc.`
are numbers the paper takes from the run's logs and notes rather than from a script (for example the
term bank's size and the serving throughput); their `source` says where they come from, and
`check.py` lists them as *documented*.

### The package step

The term-use and size numbers come from `paper/scripts/paper_stats.py`, which reads every
translation in both arms. `terms_numbers.py` checks its published output against the paper; to
recompute that output from the translations themselves:

```bash
python3 reproduce/download.py --with-package   # adds auto/ and plain/, about 6.4 GB
bash reproduce/package.sh                      # checksums, paper_stats.py, fold_check.py, terms_numbers.py
python3 reproduce/check.py
```

This needs about 7 GB of free disk: 6.4 GB for the package and about 0.5 GB of intermediate files.
With two processes (`PROCS=2`, the default) it took 38 minutes on a machine with 2 vCPUs and 4 GB of
memory: about 1 minute for the checksums, 18 for `paper_stats.py` and 19 for `fold_check.py`. That run gave a `paper_stats.json`,
`paper_tables.txt` and `fold_check.json` byte-identical to the published ones; `per_term_specific.tsv`
had the same counts (only the order of tied words in its last column differed) and
`samples_differ.jsonl` the same lines in another order, because the parts finish in a different order.

For a smoke test, `python3 reproduce/download.py --package-parts 2` fetches 2 of the 128 main-run
parts and the plain arm (about 270 MB), and `PARTS=2 bash reproduce/package.sh` runs on those in
under a minute. Its term numbers do not match the paper, and `check.py` says so.

## What is in this repository

| folder | what |
|---|---|
| `reproduce/` | download, the steps above, `expected.json` and `check.py` |
| `paper/scripts/` | `paper_stats.py` and `paper_tables.py` (term use and size from the package), `fold_check.py` (the term measure with and without vowel folding), `prompt_appendix.py` (Appendix A from `harness/prompts.py`) |
| `harness/` | `prompts.py`, the prompt the translations were made with (prompt v4, verbatim in Appendix A), and `terminology.py`, the measure of whether a translation used the bank's word |
| `termbank/` | `lookup.py` and `subjects.py`, the term normaliser and field groups that the measure imports, and `preferred.json`, the two reviewer decisions |
| `pilot/` | the analysis of the model pilot: `analyze.py` (term adoption, tokens, cost) and `analyze_ratings.py` (the blind native-speaker ratings) |
| `judge/` | the LLM judges: prompts, the batch runner, the pool builders and the analyses. Included as a record of how the judgements were made; **do not rerun** (see below) |

Some docstrings in `harness/` and `judge/` name modules of the translation harness
(`translate.py`, `autolookup.py`, `postprocess.py`, `tooluse.py`). Those are part of the run's code
archived in the dataset, not of this repository.

## How the translations were made

This is a note on the run; its code is not needed here. The code as it ran is archived in the
dataset as `code/dolci_code.tgz`, and the paper describes the method.

- **Model and serving.** Muse Spark Open, with its NVFP4 weights, served with vLLM on the
  MareNostrum 5 supercomputer: four nodes of four H100 GPUs per deployment, tensor-parallel within
  a node and pipeline-parallel across nodes, with the experts run as W4A16 Marlin kernels. Up to 512
  requests at once, a context of 65,536 tokens, at most 16,384 output tokens, reasoning effort "low".
- **One conversation.** The harness finds every term that Íðorðabankinn lists in the English
  conversation, guesses the conversation's fields from them, and puts the bank's entries in the
  prompt as a glossary. The reply is parsed back into turns and cleaned up; if English is left in
  it, one repair call returns it with the problem named. In tool-use conversations only the spoken
  turns are translated, and function definitions, calls and tool output are spliced back unchanged.
- **The plain arm.** A uniform random 100,000 of the conversations were translated a second time
  with the same rules but no glossary and no terminology rule, for the paired comparison.
- **Cost.** 1,235.8 node-hours in all.
- **The prompt** is `harness/prompts.py`, printed verbatim in Appendix A of the paper.

The term bank's data is not ours to redistribute and is not in this repository. The entries shown
to the model for each conversation are stored with its translation in the dataset.

## The LLM judges

The judges (Claude models) ran on OpenRouter's batch API for about 62 US dollars in all. Every call
they made, with its verdict, error spans and cost, is in the dataset under `judge/runs/`, and the
item pools are under `judge/data/`. `reproduce/judge_numbers.py` recomputes the paper's numbers
from those calls. Do not rerun the judges to check the paper: the calls cost money, and the models'
answers are not deterministic. `judge/README.md` describes the design and every run.

## Licences

The code is under the MIT licence (`LICENSE`). Dolci-Instruct-SFT is released under ODC-BY 1.0.
The translations were made with Muse Spark Open, whose licence requires models trained on them to
display "Built with Muse Spark Open". Íðorðabankinn belongs to the Árni Magnússon Institute for
Icelandic Studies.

## Funding

This work was carried out in the TrustLLM project, funded by the European Union's Horizon Europe
research and innovation programme under grant agreement No. 101135671. We acknowledge the EuroHPC
Joint Undertaking for awarding the TrustLLM project access to MareNostrum 5, hosted by the
Barcelona Supercomputing Center.

## Citation

If you use the dataset or this code, please cite the paper:

```bibtex
@misc{einarsson2026groundingtranslationinstructiondata,
  title={Grounding the Translation of Instruction Data in a Term Bank: 1.5 Million Icelandic Conversations},
  author={Hafsteinn Einarsson},
  year={2026},
  eprint={2612.09840},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2612.09840},
}
```
