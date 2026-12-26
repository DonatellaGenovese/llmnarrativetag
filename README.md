# Generating Reliable XAI Narratives for Deep Classifiers in High-Energy Physics

This repository turns the decision of a jet classifier into a natural-language explanation. The classifier is distilled into an interpretable surrogate over physical observables, an LLM narrates that surrogate under a tagging contract, and a deterministic parser delivers the narrative only if every tag matches.

## Pipeline

![Verified narrative generation pipeline](figures/pipeline.png)

The classifier is distilled into an EBM surrogate. Each jet's local explanation becomes an artefact, which is formatted into a tagged prompt and passed to an LLM. A deterministic parser checks each tag against the artefact. When it rejects a narrative, the failures go back to the same model for a rewrite, up to five attempts, and the first narrative that passes is delivered. Before any model is called, the system abstains when the surrogate does not reproduce the classifier's decision.

## Case Study

Jets from [TopLandscape](https://zenodo.org/record/2603256): hadronically decaying top jets against a QCD dijet background, anti-kT R = 0.8, pT in [550, 650] GeV, on the official splits of 1.2 M train, 400 k validation and 400 k test jets.

The classifier explained is the [Particle Transformer](https://arxiv.org/abs/2202.03772), pretrained on JetClass and fine-tuned on TopLandscape (seeds 42, 43 and 44; accuracy 0.9435 ± 0.0002, AUC 0.9876 ± 0.0001). The narratives explain seed 42.

Five LLMs are benchmarked as narrators: Gemini 3.5 Flash, Gemini 3.5 Flash-Lite and DeepSeek Flash through their APIs, and GPT-OSS-120B and Qwen3.8-27B served with vLLM on our own GPUs. See [LLM-as-a-judge](#llm-as-a-judge) for the qualitative comparison.

## Getting Started

Use Bash on Linux x86-64 with [uv](https://docs.astral.sh/uv/getting-started/installation/)
and a C++ compiler. The first sync downloads Python and the locked dependencies.
We tested these commands with uv 0.14.0.

```bash
git clone https://github.com/DonatellaGenovese/llmnarrativetag.git
cd llmnarrativetag
uv sync --locked
uv run --locked -m unittest discover -s tests
```

This runs the unit tests without a GPU or API keys. Tests that need local
feature tables and fitted models are skipped on a fresh checkout. Run all
subsequent commands from the repository root.

Each project pins Python in `.python-version` and dependencies in `uv.lock`.
Run commands with `uv run --locked`. The repository root selects `core` by
default. Use `--project` to select ParT or vLLM. No activation is needed.

| Environment | Python | Use |
|---|---|---|
| [core](pyproject.toml) | 3.10.22 | FastJet observables, surrogate fitting, narratives and evaluation |
| [part](envs/part/pyproject.toml) | 3.10.22 | ParT training and inference with Weaver and PyTorch (CUDA 12.6) |
| [vllm](envs/vllm/pyproject.toml) | 3.12.16 | Local LLM serving with vLLM (CUDA 12.9) |

Install the other projects only for the stages you need.

```bash
uv sync --locked --project envs/part   # training and inference
uv sync --locked --project envs/vllm   # local LLM serving
```

With all three installed, `./scripts/check_uv.sh` checks the environments
offline. Add `--gpu` to test CUDA and the vLLM CLI on a GPU.

### 1) Fine-tuning ParT

Download TopLandscape and prepare the local dataset paths. The downloader
updates `DATADIR_TopLandscape` in `particle_transformer/env.sh`.

```bash
mkdir -p particle_transformer/{models,logs}
test -f particle_transformer/env.sh || cp particle_transformer/env.sh.template particle_transformer/env.sh
uv run --locked --project envs/part python particle_transformer/get_datasets.py TopLandscape \
    -d "$PWD/particle_transformer/datasets" -e particle_transformer/env.sh
```

Place the JetClass-pretrained [ParT checkpoint](https://github.com/jet-universe/particle_transformer/tree/2925bdb/models)
at `particle_transformer/models/ParT_kin.pt`. The [vendored code](particle_transformer/README.md)
comes from upstream commit `2925bdb`. The checkpoint and datasets are stored locally.

Fine-tune ParT on a GPU with seed 42 and export the raw logits for all
three splits from the best checkpoint. The seeded Weaver launcher and both
export scripts select `envs/part` with uv. The example assumes one seed-42 run.

```bash
(
    set -e
    export SEED=42 COMMENT=_seed42 PATH="$PWD/scripts/seeded_bin:$PATH"
    (cd particle_transformer && ./train_TopLandscape.sh ParT-FineTune kin)
    shopt -s nullglob
    runs=("$PWD"/particle_transformer/training/TopLandscape/ParT-FineTune/*_seed42)
    if (( ${#runs[@]} != 1 )); then
        echo "Expected one seed-42 run. Check the training directory."
        exit 1
    fi
    CKPT="${runs[0]}/net_best_epoch_state.pt"
    ./scripts/infer_TopLandscape_logits.sh ParT-FineTune "$CKPT"
    ./scripts/dump_toplandscape_train_val_logits.sh "$CKPT"
)
```

Wait for all three logits files in `predict_output/` next to the checkpoint
before fitting the surrogate. Weaver's default predictions apply a softmax,
so the export scripts read the raw logits directly.

### 2) Fitting the surrogate

FastJet computes [ten observables](surrogate/basis_definitions.md) per jet.
Ridge, an EBM without interactions and a GBDT are fitted to the teacher's
logit difference `t(j) = z_top(j) - z_qcd(j)`. The EBM supplies the explanations.

If you have multiple ParT runs, export `PRED_DIR` with the absolute path
to the selected run's `predict_output/` directory before fitting.

```bash
./surrogate/scripts/run_official_top.sh
uv run --locked -m surrogate.eval_classifier_metrics \
    --predictions surrogate/outputs/top/models/test_predictions.parquet \
    --model-dir surrogate/outputs/top/models
```

The fit writes to `surrogate/outputs/top/{features,models}`. You can then
run two optional controls.

```bash
uv run --locked -m surrogate.seed_variance              # vary the surrogate seed
./surrogate/scripts/run_label_classifiers.sh   # fit to truth labels
```

## Generating and verifying narratives

The narrator tags numbers, threshold-governed words and, from `top-v18`,
the decision (`[DEC]top[/DEC]` or `[DEC]qcd[/DEC]`). The verifier checks
the tags against the jet's artefact. Contradictions in free prose still
need qualitative review. The [configuration](narrative/configs/narrative_top.yaml)
specifies the inputs, prompt, glossary and generators.

The `top-v21` prompt makes the direction rule explicit. The verifier uses
the rounded `phi` in the artefact. The `[D<i>]` tag uses `decision` for
non-negative values and `other_class` for negative values. At zero this is
a tagging convention, and the reported value gives no evidence for either class.

Prepare the inputs and preview the API runs offline. The launcher checks
the saved jet sample for `BLOCK` and lists the output files. This preview
needs no credentials. Keep `BLOCK` set for the remaining commands.

```bash
uv run --locked -m narrative.stats
uv run --locked -m narrative.gate_top
uv run --locked -m narrative.artefact --validate 3000

BLOCK=uniform500
DRY_RUN=1 ./scripts/run_generators.sh "$BLOCK"
```

Retraining with the same seed can produce slightly different logits. If the
check fails because you fitted a new teacher or surrogate, keep the tracked
sample intact and use a separate block for that fit.

```bash
# Only for a new fit
BLOCK=uniform500_refit
JETS="narrative/outputs/top/narratives/${BLOCK}_jets.json"
uv run --locked -m narrative.select_top_jets --n 500 --seed 3 --out "$JETS"
DRY_RUN=1 ./scripts/run_generators.sh "$BLOCK"
```

**API generators** use Vertex AI for Gemini and the DeepSeek API for
DeepSeek Flash. Configure the credentials below and set `GOOGLE_CLOUD_PROJECT`.
Use `global` if you set `GOOGLE_CLOUD_LOCATION` for Gemini.
The next command makes paid calls for all three API generators. To run
one model, prefix it with `ONLY=deepseek-flash` or another configured name.

```bash
./scripts/run_generators.sh "$BLOCK"
```

| `--backend` | protocol | credential |
|---|---|---|
| `aistudio` | google-genai | `GOOGLE_API_KEY` |
| `vertex` | google-genai | application default credentials |
| `deepseek` | OpenAI-compatible | `DEEPSEEK_API_KEY` |
| `groq` | OpenAI-compatible | `GROQ_API_KEY` |
| `vllm` | OpenAI-compatible, local server | none (`VLLM_BASE_URL`, default `http://localhost:8000/v1`) |

**Local generators** run one at a time. Open a second terminal at the
repository root and download the [pinned weights](scripts/vllm_models.sh)
and tokenizer files once (about 96 GB total). Set `VLLM_MODELS` to
override the model directory before downloading and serving.

```bash
./scripts/setup_vllm.sh weights gpt-oss-120b qwen3.8-27b
```

In that terminal, start GPT-OSS-120B on two GPUs.

```bash
source scripts/vllm_models.sh
MODEL=gpt-oss-120b
vllm_model "$MODEL"
uv run --locked --project envs/vllm vllm serve "$MODEL_DIR" \
    --served-model-name "$MODEL" --tensor-parallel-size "$TP" \
    --host 127.0.0.1 --port 8000 $SERVE_ARGS
```

Once the server is ready, run the generator in the terminal where `BLOCK` is set.

```bash
export VLLM_BASE_URL="http://127.0.0.1:8000/v1"
ONLY=gpt-oss-120b ./scripts/run_generators.sh "$BLOCK"
```

When generation finishes, stop the server with Ctrl+C. Repeat the server
and generator commands with `MODEL=qwen3.8-27b` and `ONLY=qwen3.8-27b`
for Qwen (one GPU).

Once all five generators finish, compare the first and final attempts.

```bash
uv run --locked -m narrative.blocks_report --blocks "$BLOCK" --attempt first --strict
uv run --locked -m narrative.blocks_report --blocks "$BLOCK" --attempt final --strict
```

## LLM-as-a-judge

The default [judge-v3 prompt](evaluation/judge_prompt_v3.yaml) scores Linguistic
Realization, Physical Soundness and Overall Satisfaction on a 0–3 scale.
The judges (GLM 5.3 and Muse Spark 1.3 by default) see only the final narrative
with its tags removed. The [rubrics](evaluation/judge_rubrics.md) describe each score.

First use the deterministic results to select three generators. No ranking is
hardcoded. Without a selection the preview and runner use all configured generators.

```bash
uv run --locked -m evaluation.judge --from-runs uniform500 --dry-run
uv run --locked -m evaluation.judge --from-runs uniform500 --models "$G1" "$G2" "$G3" --dry-run
./run_judges.sh uniform500 "$G1" "$G2" "$G3"  # paid calls after selection
```

A jet enters the comparison only if every selected generator delivered a
narrative that passes fresh verification. A first attempt counts if it was
delivered immediately. An abstention or failure excludes that jet for everyone.
Report delivery rates separately on all 471 eligible jets in the frozen 500.
Use `--jets` for a subset of complete groups. Rerunning the same command resumes
the judgments. Output filenames include the block, prompt version and a digest
of the paired inputs and rubric.

### Human annotation and agreement

Use the same block and generator names as in the judge run. The offline preview
prints the full JSONL path. Set `VOTES` to that path and `N_JETS` to the chosen
number of common jets. When several selections exist for a block, using the
explicit path identifies the right one.

```bash
DRY_RUN=1 ./run_judges.sh uniform500 "$G1" "$G2" "$G3"
uv run --locked -m evaluation.judge_report --input "$VOTES" --by-model
SET=evaluation/annotations_uniform500
uv run --locked -m narrative.make_annotation_set --block uniform500 --models "$G1" "$G2" "$G3" \
    --per-model "$N_JETS" --seed 11 --out "$SET"
uv run --locked -m evaluation.judge_report --input "$VOTES" --set "$SET"
```

The annotation script draws whole jets uniformly without replacement, then
shuffles the texts. Omitting `--per-model` includes all common jets. If the
judge run used `--jets`, repeat that option with the same IDs. The resulting
set has one narrative per selected generator for each selected jet.

Give each annotator **only** `items/`, `scoring_sheet.csv` and
`judge_rubrics.md`. Keep `KEY.csv` and `results/` private. Save completed
sheets as `$SET/results/annotator_1.csv`, `annotator_2.csv`, etc. Keep the IDs
and column names unchanged. Each dimension takes an integer from 0 to 3.

```bash
uv run --locked -m evaluation.agreement --set "$SET"
```

The report exports a separate column per judge and dimension. Agreement is
computed for each judge separately. Both commands accept `--judge NAME`.
Use `--rep N` on the report to select one repetition (default 0) and `--out`
for a fresh report directory. With a custom directory, put the human sheets
there too and pass it to `agreement --results`. Incomplete or mismatched
inputs stop the comparison. A new export never overwrites existing CSVs.

The original v16 set and results remain in `evaluation/annotation_set/` and
`evaluation/results/`. Run `uv run --locked -m evaluation.agreement` without arguments
to reproduce that historical comparison. The v1 and v2 results retain Internal
Consistency. The v3 reports use Physical Soundness.

## Results

**Surrogate fidelity** on the test set, for the seed-42 teacher. ADO is average decision ordering; the teacher's is measured against the physical truth ordering rather than against itself. The EBM numbers are stable across five EBM seeds to the fourth decimal.

| model | R² | ADO | decision agreement | AUC |
|---|---|---|---|---|
| Ridge | 0.871 | 0.960 | 0.922 | 0.957 |
| **EBM (ours)** | **0.936** | **0.980** | **0.942** | **0.976** |
| GBDT | 0.956 | 0.985 | 0.955 | 0.980 |
| ParT (teacher) | | 0.988 | | 0.988 |

**Delivery under verification**, v17: the same 100 random test jets for every model, 83 narrated and 17 withheld by the residual gate used at the time. `TOTAL` is the strict conjunction of `Faith` (every tagged number matches), `Comp` (all tags present), `Form` (no malformed tag), `NoBare` (no digit outside a tag) and `Read` (every tagged word is the one its number implies). `attempts` is the mean number of attempts over the narratives delivered within five.

| model | TOTAL, first attempt | TOTAL, after refinement | attempts |
|---|---|---|---|
| Gemini 3.5 Flash | 0.88 | **1.00** | 1.12 |
| Gemini 3.5 Flash-Lite | 0.52 | 0.93 | 1.56 |
| DeepSeek Flash | 0.93 | **1.00** | 1.07 |
| GPT-OSS 120B | 0.07 | 0.78 | 2.18 |
| Qwen3.8 27B | 0.45 | 0.84 | 1.61 |

Since v17 the top-tagging gate works on decisions and ranks (`narrative/gate_top.py`). On test it narrates 75 % of jets in full and 19 % with a caveat, and withholds 6 %. The residual gate it replaces withheld 21 %, almost half of them jets on which tagger and surrogate were both confident and agreed.

## Citation

H. Qu, C. Li and S. Qian, *Particle Transformer for Jet Tagging*, ICML 2022, PMLR **162** (2022) 18281. [arXiv:2202.03772](https://arxiv.org/abs/2202.03772)

H. Qu, C. Li and S. Qian, *JetClass: A Large-Scale Dataset for Deep Learning in Jet Physics*, Zenodo (2022). [doi:10.5281/zenodo.6601445](https://doi.org/10.5281/zenodo.6601445)

G. Kasieczka, T. Plehn, J. Thompson and M. Russell, *Top Quark Tagging Reference Dataset*, Zenodo (2019). [doi:10.5281/zenodo.2603256](https://doi.org/10.5281/zenodo.2603256)

G. Kasieczka, T. Plehn, A. Butter et al., *The Machine Learning Landscape of Top Taggers*, SciPost Phys. **7** (2019) 014. [arXiv:1902.09914](https://arxiv.org/abs/1902.09914)

Y. Lou, R. Caruana and J. Gehrke, *Intelligible Models for Classification and Regression*, KDD 2012, 150. [doi:10.1145/2339530.2339556](https://doi.org/10.1145/2339530.2339556)

H. Nori, S. Jenkins, P. Koch and R. Caruana, *InterpretML: A Unified Framework for Machine Learning Interpretability*, (2019). [arXiv:1909.09223](https://arxiv.org/abs/1909.09223)

M. Cacciari, G. P. Salam and G. Soyez, *FastJet User Manual*, Eur. Phys. J. C **72** (2012) 1896. [arXiv:1111.6097](https://arxiv.org/abs/1111.6097)

[fastjet-contrib](https://fastjet.hepforge.org/contrib/) and [hqucms/weaver-core](https://github.com/hqucms/weaver-core)
