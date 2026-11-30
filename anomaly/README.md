# Anomaly detection (supplementary use case)

The narrative pipeline of the top tagger, applied to a weakly supervised anomaly detector on the same jets. Everything specific to it lives in this directory. The core (`surrogate/`, `narrative/`, `evaluation/`) does not import it: the AD config names `task: anomaly.narrative.task`, and the core loads that module only when the config asks for it (`narrative/task.py`). Deleting this directory leaves the top-tagging pipeline unchanged.

An IAD classifier is trained on the frozen ParT class token `x_cls` to tell a data sample (QCD plus top jets injected at a signal fraction f) from a pure QCD reference. It learns only which jets are over-represented with respect to the reference, so its narratives may describe how a jet differs from the background but never what produced it. The narratives explain f = 10 %, detector seed 0.

## Layout

| path | what |
|---|---|
| `transfer.py`, `baselines.py`, `metrics.py`, `summarize_seeds.py` | the detector (E1) and its baselines |
| `prepare_surrogate_inputs.py`, `eval_surrogates.py` | surrogate inputs and fidelity (E2); the fit itself is `surrogate.train_surrogates_top --scores` |
| `gate.py` | abstention gate on rarities |
| `narrative/artefact.py` | the AD artefact: decision, detector rarity and band, surrogate band, contributions |
| `narrative/task.py` | the plug-in for the core: AD tags, sign-only directions, the identity check |
| `narrative/select_jets.py` | jet sample by detector band × true label |
| `configs/`, `prompts/` | narrative config, glossary, prompt `ad-v4` |
| `evaluation/judge_prompt_ad_v1.yaml` | judge rubric for AD |
| `scripts/` | embedding dump and SLURM jobs |
| `slides/` | an example item (jet 13865) |

## Running

```bash
conda activate part-surrogate
export PYTHONPATH="$PWD"                                   # from the repository root

# E1-E2: detector, surrogates, gate
sbatch anomaly/scripts/slurm/dump_embeddings.sbatch        # x_cls for train/val/test
sbatch anomaly/scripts/slurm/anomaly_iad.sbatch            # python -m anomaly.transfer --seed s ..., then anomaly.summarize_seeds
sbatch anomaly/scripts/slurm/anomaly_surrogate.sbatch      # anomaly.prepare_surrogate_inputs + surrogate.train_surrogates_top per run
python -m anomaly.eval_surrogates                          # fidelity at the 10 % working point
python -m anomaly.gate                                     # abstention gate, calibrated per run

# Narratives: the core pipeline with the AD config
python -m anomaly.narrative.select_jets                    # ad100_jets.json
CFG=anomaly/configs/narrative_anomaly.yaml ./scripts/run_generators.sh <block> <jets_file>
sbatch --export=ALL,MODEL=qwen3.8-27b,CFG=anomaly/configs/narrative_anomaly.yaml,BLOCK=<block>,JETS=<jets_file> \
    scripts/slurm/vllm_generate.sbatch
python -m narrative.blocks_report --config anomaly/configs/narrative_anomaly.yaml --blocks ad100 --attempt final

# Judges
python -m evaluation.judge --config anomaly/configs/narrative_anomaly.yaml \
    --prompt anomaly/evaluation/judge_prompt_ad_v1.yaml --from-runs pilot100 ...
```

The surrogates are fit on one half of the validation split, selected on the other half (split by jet parity), and reported on test; train is excluded because it is in-sample for the detector.

The system abstains when detector and surrogate take different decisions. It narrates with a caveat when their rarities are more than ten times apart and fall in different bands. The jet sample is drawn by detector band × true label, which covers false alarms and missed tops; no artefact carries the label.

## Results

**Detector** (E1), top-jet efficiency at 10 % QCD background efficiency, mean ± sd over five seeds: 0.954 ± 0.005 at f = 10 %, 0.933 ± 0.013 at 5 % and 0.862 ± 0.061 at 1 %. For reference, a supervised classifier on the same latent reaches 0.972 and a soft-drop-mass cut 0.669.

**Surrogate fidelity** on the detector logit (E2), f = 10 %, test set, mean over five detector seeds. Decision agreement is at the 10 % working point, with the surrogate's threshold matched by quantile.

| model | R² | ADO | decision agreement | AUC |
|---|---|---|---|---|
| Ridge | 0.615 | 0.918 | 0.829 | 0.919 |
| **EBM (ours)** | **0.761** | **0.948** | **0.898** | **0.949** |
| GBDT | 0.835 | 0.968 | 0.942 | 0.968 |
| IAD (detector) | | 0.974 | | 0.974 |

The EBM's explanation is not dominated by the mass: its leading terms are n_const, m, C2, N3 and tau32. Across detector seeds, 91 % of jets keep the same leading observable.

**Delivery under verification**, pilot100 (prompt `ad-v4`): 100 test jets stratified by detector band and true label, 82 narrated, 18 withheld. `Ident` checks that no particle, process or signal is named; all five models score it 1.00.

| model | TOTAL, first attempt | TOTAL, after refinement | attempts |
|---|---|---|---|
| Gemini 3.5 Flash | 0.85 | **1.00** | 1.15 |
| Gemini 3.5 Flash-Lite | 0.57 | 0.96 | 1.44 |
| DeepSeek Flash | 0.88 | **1.00** | 1.12 |
| GPT-OSS 120B | 0.22 | 0.85 | 2.04 |
| Qwen3.8 27B | 0.72 | 0.98 | 1.26 |
