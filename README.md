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

The project uses two environments, because the teacher and the rest have incompatible dependency stacks. Everything is run from the repository root. The datasets, checkpoints, teacher logits, feature tables and narrative runs are not tracked here: they are large, and the steps below reproduce them.

```bash
# Observables, surrogate, narrative, evaluation
conda env create -f environment.yaml
conda activate part-surrogate
export PYTHONPATH="$PWD"

# ParT inference only
python -m venv particle_transformer/.venv
source particle_transformer/.venv/bin/activate
pip install torch weaver-core awkward
```

FastJet and fjcontrib come from conda-forge rather than pip, because the observables are computed through cppyy against the C++ headers and shared libraries, which `fjcontrib_loader.py` resolves under `sys.prefix`.

The vLLM generators need a third environment and GPU nodes; `scripts/setup_vllm.sh` builds it and `scripts/vllm_models.sh` pins the models, their revisions and their tensor parallelism.

### 1) Fine-tuning ParT

`particle_transformer/` vendors the upstream toolkit at commit `2925bdb`: the network definitions, the dataloader, the weaver configs and the train scripts, copied verbatim. Fetch the dataset and fine-tune the teacher there.

```bash
cd particle_transformer
./get_datasets.py TopLandscape -d datasets
./train_TopLandscape.sh ParT-FineTune kin
cd ..
```

The fine-tune starts from upstream's JetClass-pretrained `models/ParT_kin.pt`, so that file has to be in place first. This repository never trains on JetClass itself. On Leonardo, `scripts/slurm/part1_finetune.sbatch` runs the seeded fine-tune.

Then dump the teacher logits. `predict_TopLandscape_logits.py` exists because weaver's own `--predict` applies a softmax before writing and never exports the raw logits, which are the quantity the surrogate is fit to.

```bash
source particle_transformer/.venv/bin/activate
./scripts/infer_TopLandscape_logits.sh ParT-FineTune <checkpoint>   # test split
./scripts/dump_toplandscape_train_val_logits.sh                     # train and validation
```

Both scripts step into `particle_transformer/` on their own, since weaver resolves its configs relative to that tree, and both discover the timestamped run directory rather than assume one.

### 2) Fitting the surrogate

Ten substructure observables, pre-registered in [`surrogate/basis_definitions.md`](surrogate/basis_definitions.md), are computed with FastJet and joined to the ParT logits. Three models are then fit on the logit difference `t(j) = z_top(j) - z_qcd(j)`: Ridge as an additive-linear lower bound, an EBM with no interactions as the interpretable surrogate, and an unconstrained GBDT as an upper bound.

```bash
conda activate part-surrogate
./surrogate/scripts/run_official_top.sh        # features, then Ridge / EBM / GBDT
python -m surrogate.eval_classifier_metrics --predictions surrogate/outputs/top/models/test_predictions.parquet
python -m surrogate.seed_variance              # ADO, and each gap's stability across seeds
./surrogate/scripts/run_label_classifiers.sh   # control: the same models fit on truth labels
```

`surrogate/outputs/top/{features,models}` are symlinks to the current teacher's directory (`top_seed42/`); `surrogate/outputs/README.txt` explains how to switch teacher. Feature tables and fitted models stay local. The numbers they produce are copied into [`surrogate/metrics/top/`](surrogate/metrics/top/) and tracked.

## Generating and verifying narratives

The surrogate's decomposition of one jet becomes an artefact. The narrator must wrap every artefact-derived number and every threshold-governed word in a labelled tag. Checking a claim is then a regular expression and an equality test, with no second model in the loop.

Starting with `top-v18`, the narrator must state the tagger's decision as
`[DEC]top[/DEC]` or `[DEC]qcd[/DEC]`. The verifier compares each tagged class
with the artefact. Contradictions in free prose still require qualitative
review. Reports and judges use each record's prompt ID, so historical runs
and the illustrated `top-v17` example retain their original tag requirements.

The config `narrative/configs/narrative_top.yaml` names the inputs, prompt, glossary and generators.

```bash
# Once per surrogate fit
python -m narrative.stats                      # reference percentiles, frozen from the val split
python -m narrative.gate_top                   # abstention gate, calibrated on val
python -m narrative.artefact --validate 3000   # offline check, no API key needed

# The jet sample: drawn once, then every model narrates the same jets
BLOCK=uniform500
JETS=narrative/outputs/top/narratives/${BLOCK}_jets.json
# Use the saved file. Only create it if absent.
test -f "$JETS" || python -m narrative.select_top_jets --n 500 --seed 3
python -m narrative.select_top_jets --check "$JETS"

# Generation: API generators on the login node, vLLM generators on a GPU node
./scripts/run_generators.sh "$BLOCK" "$JETS"
sbatch --export=ALL,MODEL=gpt-oss-120b,BLOCK="$BLOCK",JETS="$JETS" \
    scripts/slurm/vllm_generate.sbatch
sbatch --gres=gpu:1 --cpus-per-task=8 --mem=120G \
    --export=ALL,MODEL=qwen3.8-27b,BLOCK="$BLOCK",JETS="$JETS" \
    scripts/slurm/vllm_generate.sbatch

# Preview available results while jobs are running
python -m narrative.blocks_report --blocks "$BLOCK" --attempt final

# Paper tables after all jobs finish
python -m narrative.blocks_report --blocks "$BLOCK" --attempt first --strict
python -m narrative.blocks_report --blocks "$BLOCK" --attempt final --strict
```

### Resuming interrupted generation

Repeat the same command with the same block and sample. For vLLM, resubmit
the same job configuration. The worker count can change. Each model keeps
its own `<block>_<name>.jsonl.resume/` directory beside the final JSONL.
Keep it with the output. The orchestrator saves each verified attempt there
and checks the ordered sample, artefacts, prompt, generation settings and
verifier before resuming. Use a fresh block for a different experiment.
Existing JSONL files without a resume manifest are preserved and cannot be
resumed automatically.

A completed jet, an abstention and an exhausted verification budget are
final. A technical error is recorded in `request_errors` and leaves the same
attempt pending, including its seed and refinement history. If any requests
remain unresolved, the command exits with an error. A request still in
flight at interruption may need to be sent again. Only a complete run
produces the final JSONL, with one record per jet in sample order.

### Reference and sampling protocol

Every percentile in an artefact (the tagger's score, the reconstruction, each observable's position and rarity within the other class) is read against distributions built once on the validation split (`inputs.reference`) and frozen; the test jets being explained are never their own reference.

The system abstains when the surrogate takes the other decision. It narrates with a caveat when the surrogate agrees but places the jet far from where the classifier does, more than X percentile points apart in rank. X is calibrated on val as the empirical quantile of that rank difference, over the jets on which the two agree, that leaves 20 % of the narrated jets with a caveat; it is applied unchanged to test. Everything else is narrated in full. `python -m narrative.gate_sensitivity` shows the effect of other targets.

EBM predictions and additive terms use the training medians stored in
`ebm.joblib` for missing or non-finite observables. This also applies when
calibrating the gate and computing reconstruction residuals. Observable
percentiles use only finite measurements. Diagnostic artefacts list any
replaced fields in `meta.imputed_observables`. Only jets with complete
measurements are eligible for generation.

The uniform500 benchmark draws 500 distinct test jets without replacement
with NumPy's default_rng (seed 3). The only eligibility requirement is that
all ten observables are finite. Prior pilot membership, labels and model
outputs do not affect selection. The gate runs after sampling. Abstentions
stay in the sample and count towards coverage. Delivery rates use only the
jets admitted by the gate. Truth labels stay in diagnostic metadata.

All generators use the same saved row indices. The offline check reproduces
the draw and compares jet IDs, diagnostics, regimes and fingerprints of the
artefacts, gate and reference distributions. Use a separate block and sample
file for every new draw. Keep uniform500 reports separate from v17 and the
stratified pilot100. The paper's example figures use the historical top500
pool independently of benchmark membership.

### Checking report completeness

By default, `blocks_report.py` warns about incomplete runs on stderr. While
a final JSONL is missing, it can read completed per-jet checkpoints. The
automatic uniform reports from `scripts/run_generators.sh` are previews.
Historical blocks without a uniform sample manifest remain available in
this mode.

For paper results use `--strict`. It requires the complete generator list
and a final JSONL for each model. It checks row and jet IDs, decisions,
regimes and the joint artefact digest against `<block>_jets.json`. It also
checks the configured model and backend, rendered prompt hash, refinement
version and attempt history. A mismatch stops the report before any table
is printed. Pooled uniform blocks must have disjoint jets and matching
reference fingerprints.

Both views re-verify the generated text. An exhausted verification budget
counts as a failure in the denominator. Abstentions are excluded. Resolved
request errors do not consume attempts, and unresolved errors block strict
reports. The final view includes the distribution of attempts to delivery.

| `--backend` | protocol | credential |
|---|---|---|
| `aistudio` | google-genai | `GOOGLE_API_KEY` |
| `vertex` | google-genai | application default credentials |
| `deepseek` | OpenAI-compatible | `DEEPSEEK_API_KEY` |
| `groq` | OpenAI-compatible | `GROQ_API_KEY` |
| `vllm` | OpenAI-compatible, served by us on Leonardo | none (`VLLM_BASE_URL`, default `http://localhost:8000/v1`) |

## LLM-as-a-judge

The default [judge-v3 prompt](evaluation/judge_prompt_v3.yaml) scores Linguistic
Realization, Physical Soundness and Overall Satisfaction on a 0–3 scale.
The judges (GLM 5.3 and Muse Spark 1.3 by default) see only the final narrative
with its tags removed. The [rubrics](evaluation/judge_rubrics.md) describe each score.

First use the deterministic results to select three generators. No ranking is
hardcoded. Without a selection the preview and runner use all configured generators.

```bash
python -m evaluation.judge --from-runs uniform500 --dry-run
python -m evaluation.judge --from-runs uniform500 --models "$G1" "$G2" "$G3" --dry-run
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
python -m evaluation.judge_report --input "$VOTES" --by-model
SET=evaluation/annotations_uniform500
python -m narrative.make_annotation_set --block uniform500 --models "$G1" "$G2" "$G3" \
    --per-model "$N_JETS" --seed 11 --out "$SET"
python -m evaluation.judge_report --input "$VOTES" --set "$SET"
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
python -m evaluation.agreement --set "$SET"
```

The report exports a separate column per judge and dimension. Agreement is
computed for each judge separately. Both commands accept `--judge NAME`.
Use `--rep N` on the report to select one repetition (default 0) and `--out`
for a fresh report directory. With a custom directory, put the human sheets
there too and pass it to `agreement --results`. Incomplete or mismatched
inputs stop the comparison. A new export never overwrites existing CSVs.

The original v16 set and results remain in `evaluation/annotation_set/` and
`evaluation/results/`. Run `python -m evaluation.agreement` without arguments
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
