# Clip alignment for bias discovery in text-to-video generators

Before bias is measured on a generated clip, this code checks whether the clip shows its caption. It is the
clip filter of *Bias discovery applied to Video generators* (Sec. III-C and App. B of the report), applied to
Wan2.1-T2V-1.3B clips from the dataset
[`skiiyuruHfOrg/open-temporal-bias-samples`](https://huggingface.co/datasets/skiiyuruHfOrg/open-temporal-bias-samples).

| Stage | What it produces | Model | Script |
|---|---|---|---|
| A | DSG questions for each caption (tuples, dependencies, yes/no questions) | Qwen3-32B | `run_questions.pbs` |
| A2 | Two rewordings of every question | Qwen3-32B | `run_questions.pbs` |
| A3 | A false version of each attribute, relation and action question (answer: no) | Qwen3-32B | `run_questions.pbs` |
| B | ETVA common-sense knowledge for each caption | Qwen3-32B | `run_questions.pbs` |
| C | Each judge's answer, vote and P(yes) for every question on every clip | one VLM judge per job | `run_judge.pbs` (cluster) or `run_judge_local.sh` (WSL2) |
| D | Combined votes, alignment per clip, keep or drop | none | `judges_viewer.ipynb`, `bias_vs_alignment_gate.ipynb` |

Stages A and B run once per caption. Stage C runs once per judge and per setting. Stage D is computed in the
notebooks, so its rules can be changed without running any model again.

## Files

| File | Runs on | Purpose |
|---|---|---|
| `setup_cluster.sh` | cluster login node, once | Environment `~/venvs/dsg_etva`, the ETVA and DSG code, Qwen3-32B and the dataset, for stages A/B |
| `run_questions.pbs`, `run_questions.py` | GPU node | Stages A, A2, A3, B |
| `repair_dsg.py` | login node | Asks you about rewordings that only reorder the original words |
| `repair_knowledge.py` | login node | Cuts runaway ETVA knowledge written before the stop fix (not needed for new runs) |
| `setup_judges.sh`, `judges.json` | cluster login node, once per judge set | Environment `~/venvs/vlm_judges`, the judge models, the dataset |
| `run_judge.pbs`, `run_judge.py` | GPU node | Stage C, one judge per job |
| `setup_local_wsl.sh` | WSL2, once | Stage C environment and the small judges on a local GPU, at the same model revisions as the cluster |
| `run_judge_local.sh`, `run_judge_both.sh`, `run_small_judges_overnight.sh` | WSL2 | Stage C locally: one run, both settings of one judge, or all small judges in both settings |
| `cleanup_models.py` | anywhere | Lists models, caches and environments by size and deletes only what you pick |
| `requirements.judges.local.lock.txt` | | Exact package versions of the local judge environment |
| `llm_stages_viewer.ipynb` | your computer | Inspect stages A/B: questions, dependencies, rewordings, false questions, knowledge |
| `judges_viewer.ipynb` | your computer | Inspect stages C/D: per-judge statistics, alignment, agreement, single clips, run comparisons, CSV export |
| `bias_vs_alignment_gate.ipynb` | your computer | How the bias results change as the alignment threshold changes |

The third-party code is not included. The setup scripts clone it into `third_party/`:
[ETVA](https://github.com/guankaisi/ETVA) (commit `bc72b1c6afbf9ff8c1fb5fff550f7508ac0924d8`; the judge prompt and
decoding settings come from it) and [DSG](https://github.com/j-min/DSG) (commit
`7330119a39f76ff90e619a8bd3ff321e71aa986b`; stage A prompts). The commits actually used are recorded in
`third_party/commits.txt` and in every `run_info.jsonl`.

## Layout

Run every script from the repository folder. The scripts look for everything at fixed places inside it:

```
clip-alignment/
├── (the scripts and notebooks of this repository)
├── third_party/ETVA, third_party/DSG     cloned by the setups
├── models/<name>/                        downloaded by the setups, each with source.json (revision)
├── data/open-temporal-bias-samples/      the dataset, with source.json (revision)
└── logs/                                 every result (see "Results")
```

`models/`, `data/`, `logs/` and `third_party/` are in `.gitignore`.

A Hugging Face token is needed only for models whose page asks you to accept a licence. `setup_judges.sh` asks
for it once and stores it in `~/.cache/huggingface/token`. Never write a token into this repository.

## Stages A and B (cluster)

The defaults are the settings used in the report: Qwen3-32B, seed 42, sampling 0.7 / 0.8 / 20 for stages A–A3,
ETVA's own settings for the knowledge (temperature 0.1, top-p 0.001).

```bash
bash setup_cluster.sh                                       # once, inside screen (Qwen3-32B is about 66 GB)
qsub run_questions.pbs                                      # test on one caption; prints a walltime for all
qsub -v MAX_CAPTIONS=all,BATCH_SIZE=4 -l walltime=HH:MM:SS run_questions.pbs
source ~/venvs/dsg_etva/bin/activate
python repair_dsg.py logs/open-temporal-bias-samples/Qwen3-32B/42   # review reordered rewordings
```

Captions already done with the same LLM and seed are skipped, so an interrupted job is simply submitted again.
Keep the same `BATCH_SIZE` for a whole run.

## Stage C: the judges

Small judges: `Qwen/Qwen3.5-4B`, `openbmb/MiniCPM-V-4.6`, `HuggingFaceTB/SmolVLM2-2.2B-Instruct` (about 20 GB).
Big judges: `OpenGVLab/InternVL3-14B-hf`, `Qwen/Qwen3.5-27B`, `google/gemma-4-31B-it` (about 150 GB).
Each judge sees 16 evenly spaced frames and answers every wording of every question with `[YES]` or `[NO]`.
A question is asked only if its parent questions were answered yes in the same wording.

The report compares two settings:

| Setting in the report | `BLIND_DESCRIPTION` | `PROMPT_VARIANT` | Results folder (`<run>`) |
|---|---|---|---|
| ETVA setting (as in ETVA's released code: caption and knowledge in one prompt) | `0` | `etva` | `Qwen3-32B_42` |
| Blind setting (the judge first describes the clip from the frames alone; caption replaced by "Not provided.") | `1` | `no_prompt` | `Qwen3-32B_42__blind__no_prompt` |

The defaults of `run_judge.pbs` (`BLIND_DESCRIPTION=1`, `PROMPT_VARIANT=etva`) are a third combination, so give
both settings explicitly.

### On the cluster (PBS)

```bash
env JUDGE_SET=small bash setup_judges.sh                    # or big, or all; once, inside screen
qsub -v JUDGE=Qwen/Qwen3.5-4B,BLIND_DESCRIPTION=0,PROMPT_VARIANT=etva,TEST_CLIPS=4 run_judge.pbs   # timing test
qsub -v JUDGE=Qwen/Qwen3.5-4B,BLIND_DESCRIPTION=0,PROMPT_VARIANT=etva -l walltime=HH:MM:SS run_judge.pbs
qsub -v JUDGE=Qwen/Qwen3.5-4B,BLIND_DESCRIPTION=1,PROMPT_VARIANT=no_prompt -l walltime=HH:MM:SS run_judge.pbs
```

A timing test writes to a separate `timing_test/` folder and prints the seconds per clip and a walltime for all
clips. Clips already judged with the same settings are skipped, so a job that runs out of time is submitted
again. Big judges may need more CPU memory while loading: `qsub -l select=1:ncpus=4:mem=96gb:ngpus=1 ...`.

### On a local GPU (WSL2)

Tested on an RTX 4090 Laptop (16 GB) with the small judges. From this folder, inside WSL2:

```bash
bash setup_local_wsl.sh                                     # once; models go to ~/models, the venv to ~/venvs
bash run_small_judges_overnight.sh                          # all small judges, both settings, unattended
bash run_judge_both.sh Qwen/Qwen3.5-4B                      # or both settings of one judge
```

If a judge stalls on a 16 GB GPU, set the NVIDIA "CUDA – Sysmem Fallback Policy" to "Prefer No Sysmem
Fallback" and use `BATCH_SIZE=4`. Windows must not sleep during a run. Every clip file records the GPU and host
that judged it, so local and cluster results can be mixed in one `logs/` folder and still be told apart.

### Adding a judge

Add an entry to `judges.json` with its Hugging Face id (model class, `"set"`, `template_kwargs`,
`batch_size`; the `_note` fields of the existing entries explain each choice), then
`bash setup_judges.sh <id>` and a timing test.

## Results

```
logs/open-temporal-bias-samples/
├── Qwen3-32B/42/                        stages A/B
│   ├── DSG/<caption_id>.json            questions, rewordings v1 v2, false questions
│   ├── ETVA_context/<caption_id>.json   knowledge
│   └── clips.csv, index.csv, run_info.jsonl
└── <judge>/42/judgement/<run>/          stage C
    ├── clips/<subset>__<clip>.json      every question, answer, vote and P(yes); the blind description
    ├── judgements.csv, clips.csv        the same as tables
    └── run_info.jsonl                   one line per job: versions, settings, ETVA's judge template
```

Clips that share a caption (different noise seeds) share its question and knowledge files. Every result file
records the model, dataset and code revisions it was made with.

## Stage D and the analysis notebooks

Copy `logs/` into this folder (from the cluster: `scp -r <user>@<login node>:<project>/logs .`), install the
packages in `requirements.analysis.txt`, and run the notebooks from the top. `judges_viewer.ipynb` downloads the
videos itself into `data/`.

A clip is kept as follows (the defaults; each rule is a setting at the top of cell 4 of `judges_viewer.ipynb`):

1. Each judge's three wordings of a question become one vote by majority (+1 yes, −1 no, 0 undecided). A
   question skipped because a parent was not answered yes counts as no.
2. A question passes when the judges' votes sum to more than 0.
3. A clip's alignment is the share of its questions that pass; the clip is kept when the alignment is at
   least 0.85.

The false questions do not enter the decision; they measure how often each judge says yes to something that is
not there.

`bias_vs_alignment_gate.ipynb` recomputes the bias results of the bias pipeline (context-aware and context-free
distributions, chance of the skew, frame test) for every alignment threshold from 0 (no gate) to 1. It reads the
bias pipeline's outputs from `../open-temporal-bias/src/outputs/run2` (that repository next to this one), or from
`data/bias_results/<version>/`; set `BIAS_VERSION` in its cell 1.

## Reproducibility

Every prompt gets its own seed, computed from `SEED` and the prompt text, so a run gives the same text whether it
is done in one job or resumed over several. PyTorch runs with deterministic algorithms. The fast linear-attention
kernels (`FAST_KERNELS=1`, default) give very slightly different numbers from the PyTorch fallback, so keep the
same choice for all runs of a judge; each job records which one it used.
