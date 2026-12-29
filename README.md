# Generating Reliable XAI Narratives for Deep Classifiers in High-Energy Physics

This repository turns the decision of a jet classifier into a natural-language explanation. The classifier is distilled into an interpretable surrogate over physical observables, an LLM narrates that surrogate under a tagging contract, and a deterministic parser delivers the narrative only if every tag matches.

## Pipeline

![Verified narrative generation pipeline](figures/pipeline.png)

The classifier is distilled into an EBM surrogate. Each jet's local explanation becomes an artefact, which is formatted into a tagged prompt and passed to an LLM. A deterministic parser checks each tag against the artefact. When it rejects a narrative, the failures go back to the same model for a rewrite, up to five attempts, and the first narrative that passes is delivered. Before any model is called, the system abstains when the surrogate does not reproduce the classifier's decision.

## Case Study

Jets from [TopLandscape](https://zenodo.org/record/2603256): hadronically decaying top jets against a QCD dijet background, anti-kT R = 0.8, pT in [550, 650] GeV, on the official splits of 1.2 M train, 400 k validation and 400 k test jets.

The classifier explained is the [Particle Transformer](https://arxiv.org/abs/2202.03772), pretrained on JetClass and fine-tuned on TopLandscape (seeds 42, 43 and 44; accuracy 0.9435 ± 0.0002, AUC 0.9876 ± 0.0001). The narratives explain seed 42.

We benchmark five narrators. Gemini 3.5 Flash, Gemini 3.5 Flash-Lite and DeepSeek-V4.1-Flash-1214 run through provider APIs. GPT-OSS-120B and Qwen3.8-27B-FP8 run locally with vLLM. See [LLM-as-a-judge](#llm-as-a-judge) for the qualitative comparison.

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
one model, prefix it with `ONLY=deepseek-v4.1-flash-1214` or another configured name.

```bash
./scripts/run_generators.sh "$BLOCK"
```

DeepSeek uses the rolling API ID `deepseek-flash`. The experiment name and
`documented_version` reflect the [provider's release listing](https://api-docs.deepseek.com/quick_start/pricing/)
on 2026-12-27. Check that listing before starting a new run. The API can
return the alias alone, so the experiment name cannot guarantee a fixed release.

Each `attempts[].completion` records the requested `model`, receipt time
(`timestamp_utc`), and available provider metadata (`served_model`,
`model_version`, `system_fingerprint`). Local jobs also record the weights'
`revision`. Missing values remain null. The run summary flags changes across
attempts, including those restored from checkpoints.

Each new completion also records the explicit reasoning settings
(`thinking_budget`, `thinking_level`, `reasoning_effort`, `enable_thinking`).
`thoughts_token_count` comes from provider usage and `reasoning_chars` counts
characters in a separate reasoning field when present. Only the length is
saved. A missing count is `null`, even when the request asks for reasoning
to be disabled. An explicit zero stays `0`.

The pipeline marks a completion as `truncated` when the provider reports
`length` or `MAX_TOKENS`. This consumes one of the five attempts. A truncated
response cannot be delivered, even if all tags pass verification. The next
rewrite receives feedback about the output limit. Reports count truncated
attempts and affected jets separately, including cuts on the first and last
attempts. Tag scores still describe the returned text. `TOTAL` requires
both passing tags and an untruncated response.

The frozen sample uses seed 3. Each generator requests seed 42 for the first
narrative of each jet and seeds 43–46 for successive rewrites. A technical
retry reuses the same seed. Strict reporting checks the seed in both the
attempt and its completion against the configured sequence.

These are requested seeds. [Gemini](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/inference)
offers best-effort repeatability. The [DeepSeek Chat Completions API](https://api-docs.deepseek.com/api/create-chat-completion/)
does not document seed support. With [vLLM](https://docs.vllm.ai/en/stable/usage/reproducibility/),
batch scheduling can affect the generated text. Keep the original JSONL files
to reproduce the analysis without generating new responses.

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

The vLLM context window is 24,576 tokens for GPT-OSS-120B and 16,384 for
Qwen. Both generators request up to 8,192 output tokens per attempt. The
larger GPT-OSS window leaves room for longer refinement prompts.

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
source scripts/vllm_models.sh
MODEL=gpt-oss-120b
vllm_model "$MODEL"
VLLM_MODEL_REVISION="$(sed -n '2p' "$MODEL_DIR/REVISION")" ONLY="$MODEL" ./scripts/run_generators.sh "$BLOCK"
```

When generation finishes, stop the server with Ctrl+C. Repeat the server
and generator commands with `MODEL=qwen3.8-27b`
for Qwen (one GPU).

Once all five generators finish, compare the first and final attempts.

```bash
uv run --locked -m narrative.blocks_report --blocks "$BLOCK" --attempt first --strict --save
uv run --locked -m narrative.blocks_report --blocks "$BLOCK" --attempt final --strict --save
```

The terminal shows two decimal places. `--save` writes four decimal places
to `${BLOCK}_report_first.txt` and `${BLOCK}_report_final.txt` beside the runs.
Previews use separate `${BLOCK}_preview_*.txt` files.

The strict final report selects the top three generators by highest final
`TOTAL`, then highest first-attempt `TOTAL`, then lowest mean number of
attempts among delivered narratives. It uses unrounded results and flags
any remaining tie at the cutoff for review.

## LLM-as-a-judge

The default [judge-v3 prompt](evaluation/judge_prompt_v3.yaml) scores Linguistic
Realization, Physical Soundness and Overall Satisfaction on a 0–3 scale.
The judge sees only the final narrative with its tags removed. The
[rubrics](evaluation/judge_rubrics.md) describe each score.

Muse Spark 1.3 is the sole default judge because its model family differs
from those of all five narrative generators. Set `META_API_KEY` for paid calls.
GLM 5.3 is optional via Mistral and requires `MISTRAL_API_KEY` for paid calls.

By default each judge scores each narrative once. Muse and GLM request
temperature 0, top-p 1 and seed 42. [Meta Chat Completions](https://dev.meta.ai/docs/protocols/chat-completions)
lists `seed` as deprecated and makes a best-effort attempt at reproducibility.
[Mistral Chat Completions](https://docs.mistral.ai/api/endpoint/chat) uses
`random_seed`. Each response records the requested settings, receipt time
in UTC and any returned model ID, version and system fingerprint.

If the provider reports a token limit, the log keeps the response with
`truncated: true` and no verdict, even when the JSON parses. Rerunning the
same command retries missing verdicts. Reports require a complete verdict
for every selected narrative.

Each run recalculates the strict final ranking from the block's generator
outputs. The preview lists the top three, the shared jets and the judge.
Missing or inconsistent results and ties at the cutoff stop automatic
selection before any API call. To resolve a tie manually, pass three
generator names after the block or use `--models` with the Python command.

```bash
DRY_RUN=1 ./run_judges.sh uniform500
./run_judges.sh uniform500  # paid Muse Spark calls
JUDGES=zai-glm-5-3 DRY_RUN=1 ./run_judges.sh uniform500  # optional GLM preview
```

A jet enters the comparison only if every selected generator delivered a
narrative that passes fresh verification. A first attempt counts if it was
delivered immediately. An abstention or failure excludes that jet for everyone.
Report delivery rates separately on all 471 eligible jets in the frozen 500.
Use `--jets` for a subset of complete groups. Rerunning the same command resumes
the judgments. Output filenames include the block, prompt version and a digest
of the paired inputs and rubric.

### Judge results by generator

Set `VOTES` to the JSONL path printed by the offline preview. Use a fresh
output directory for each export.

```bash
DRY_RUN=1 ./run_judges.sh uniform500
uv run --locked -m evaluation.judge_report --input "$VOTES" --by-model --out "${VOTES%.jsonl}_summary"
```

`judge_by_model.csv` covers all shared jets. Each row identifies the judge,
generator and repetition and reports the narrative count, mean and sample
standard deviation for each dimension. The CSV uses four decimal places.
The terminal and optional `--latex` output use two. With one jet, the
standard deviation is undefined and its CSV field is empty. Omit `--out`
for a terminal preview.

The report warns if the same judge has different recorded model versions
or request settings within a repetition. These warnings allow the export
to continue. Missing or duplicate verdicts still block the report.

### Human annotation and agreement

The annotation script uses the same top three generators and verified final
narratives as the judge. If you selected generators manually, pass the same
three names with `--models`. If the judge used `--jets`, repeat the same IDs.

Draw 20 shared jets uniformly without replacement. Each person initially
evaluates 10 jets (30 narratives). Reserve the other 10 jets for an optional
extension to 60 narratives per person. Run this command once.

```bash
SET=evaluation/annotations_uniform500
uv run --locked -m narrative.make_annotation_set --block uniform500 \
    --per-model 20 --initial-jets 10 --annotators 3 --seed 11 --out "$SET"
```

Each phase has three shuffled blocks of ten narratives. Each block
contains each jet once, with 4, 3 and 3 items per generator in rotating order.
The extension appends the reserve blocks after the first 30 items.
Blocks rotate across annotators and consecutive items use different jets.
Omit `--initial-jets` for one phase. Use `--annotators 2` for two orders.

Follow the [Google App setup](evaluation/google_app/README.md) to import
`$SET/app/Narratives.csv` and `$SET/app/Orders.csv`. Keep the workbook, the
key and the results private. After exporting the Responses sheet, use the
study ID and participant IDs from your study. For the extended analysis,
use `PHASE="$SET"` and the updated, complete Responses export.

```bash
PHASE="$SET/initial"
uv run --locked -m evaluation.import_human_ratings --set "$PHASE" \
    --input "$SET/Responses.csv" --study-id uniform500-v1 --annotators A001 A002
uv run --locked -m evaluation.judge_report --input "$VOTES" --set "$PHASE"
uv run --locked -m evaluation.agreement --set "$PHASE"
```

For offline annotation, give each person the selected phase's `items/`,
`judge_rubrics.md` and their own `scoring_sheet_*.csv`. Preserve row order,
IDs and column names. Store completed sheets as
`$PHASE/results/annotator_1.csv`, `annotator_2.csv`, etc. Each dimension
takes an integer from 0 to 3. Skip the Google import for offline sheets.

The report exports a separate column per judge and dimension. Agreement is
computed for each judge separately. Both commands accept `--judge NAME`.
Use `--rep N` on the report to select one repetition (default 0) and `--out`
for a fresh report directory. With a custom directory, put the human sheets
there too and pass it to `agreement --results`. Incomplete or mismatched
inputs stop the comparison. A new export never overwrites existing CSVs.

For each dimension, agreement compares each individual human rating (H)
with the judge's rating (J) on the same narrative. With 30 narratives and
two annotators this gives 60 paired ratings per dimension. Human means are
descriptive only. Scores 2–3 are positive and scores 0–1 are negative.

- `%pos H` and `%pos J` give the percentage of positive ratings from each source.
- Positive and negative recall show the fraction of human positives and
  human negatives respectively that the judge also assigned to that class.
  The report gives both counts for each fraction.
- `Agr %` counts both positive and negative matches over all pairs.
  `κ_bin` is unweighted Cohen's kappa on these two classes.
- Exact agreement, agreement within one point, quadratic weighted kappa
  (`κ_w`) and the mean score difference use the original 0–3 ratings.

Recall is undefined when the reference class is absent. Binary kappa is
undefined when both raters always assign the same single class. The report
shows `n/a` in these cases. For each human pair, the first annotator is the
reference for recall.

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
