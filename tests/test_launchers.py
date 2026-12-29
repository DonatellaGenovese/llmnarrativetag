"""Run launchers with a temporary home and no model server or API clients."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml


class LauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        self.repo = Path(__file__).resolve().parents[1]
        cfg = yaml.safe_load((self.repo / "narrative/configs/narrative_top.yaml").read_text())
        cfg["outputs"]["narratives"] = str(home)
        self.sample = home / "uniform500_jets.json"
        self.sample.write_text("{}")
        config = home / "test.yaml"
        config.write_text(yaml.safe_dump(cfg))
        self.env = dict(HOME=str(home), PATH=f"{home}:/usr/bin:/bin", PYTHON=sys.executable,
                        SLURM_SUBMIT_DIR=str(self.repo), CFG=str(config), REPORT="0", WORK=str(home))
        # Run configuration reads with the test interpreter. Stub all model calls.
        (home / "uv").write_text("""#!/bin/bash
set -eu
echo "uv $*" >> "$HOME/commands"
if [[ "$1" == sync ]]; then
    [[ "$UV_OFFLINE" == 1 && "$2" == --locked && "$3" == --check ]] || exit 2
    exit 0
fi
[[ "$1" == run && ( "$2" == --locked || "$2" == --no-sync ) ]] || exit 2
shift 2
if [[ "$1" == --project ]]; then shift 2; fi
[[ "$1" == python ]] || exit 2
shift
case "$1" in
    -c|-) exec "$PYTHON" -B "$@" ;;
    *) echo "stub $*" ;;
esac
""")
        (home / "nvidia-smi").write_text("""#!/bin/bash
echo "GPU probe" >&2
exit 42
""")
        for tool in ("uv", "nvidia-smi"):
            (home / tool).chmod(0o755)
        self.commands = home / "commands"

    def launch(self, script, *args, **env):
        return subprocess.run(["bash", script, *args], cwd=self.repo, env={**self.env, **env},
                              text=True, capture_output=True, timeout=20)

    def test_missing_uv_stops_before_generation(self):
        (self.sample.parent / "uv").write_text("#!/bin/bash\nexit 127\n")
        result = self.launch("scripts/run_generators.sh", "uniform500", self.sample)
        self.assertEqual(result.returncode, 127)
        self.assertNotIn("narrative.orchestrator", result.stdout)

    def test_seeded_weaver_uses_part_project(self):
        result = self.launch("scripts/seeded_bin/weaver", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"uv run --locked --project {self.repo}/envs/part python ",
                      self.commands.read_text())
        self.assertIn("scripts/weaver_seeded.py --help", result.stdout)

    def test_judge_preview_uses_core(self):
        result = self.launch("run_judges.sh", "uniform500", DRY_RUN="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("uv run --locked python -B -m evaluation.judge ", self.commands.read_text())
        self.assertIn("--dry-run", result.stdout)
        self.assertIn("--judges muse-spark-1.3 --dry-run", result.stdout)
        self.assertNotIn("--models", result.stdout)
        result = self.launch("run_judges.sh", "uniform500", DRY_RUN="1", JUDGES="zai-glm-5-3")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--judges zai-glm-5-3 --dry-run", result.stdout)

    def test_selected_generators_preflight(self):
        script = "scripts/run_generators.sh"
        for names in ["gpt-oss-120b typo", "gpt-oss-120b gpt-oss-120b"]:
            result = self.launch(script, "uniform500", self.sample, ONLY=names)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("narrative.orchestrator", result.stdout)
        result = self.launch(script, "uniform500", self.sample, ONLY="qwen3.8-27b")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("narrative.orchestrator"), 1)
        self.assertIn("--backend vllm --model qwen3.8-27b", result.stdout)

    def test_api_preview_checks_sample_without_credentials_or_generation(self):
        home = self.sample.parent
        (home / ".gcp").mkdir()
        (home / ".gcp/vertex_env.sh").write_text("exit 99")
        result = self.launch("scripts/run_generators.sh", "uniform500", DRY_RUN="1", REPORT="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("Preview:"), 3)
        self.assertIn(f"--check {self.sample}", result.stdout)
        self.assertNotIn("narrative.orchestrator", self.commands.read_text())
        self.assertNotIn("narrative.blocks_report", self.commands.read_text())
        self.assertFalse(list(home.glob("*.jsonl")))

    def test_serial_array_runs_one_configured_generator_per_task(self):
        models = [("vertex", "gemini-3.5-flash", "gemini-3.5-flash"),
                  ("vertex", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"),
                  ("deepseek", "deepseek-flash", "deepseek-v4.1-flash-1214")]
        for index, (backend, model, name) in enumerate(models):
            with self.subTest(model=name):
                result = self.launch("scripts/slurm/api_generate.sbatch",
                                     SLURM_ARRAY_TASK_ID=str(index), REPORT="1")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.count("narrative.orchestrator"), 1)
                self.assertIn(f"--backend {backend} --model {model} ", result.stdout)
                self.assertIn(f"--jets-file {self.sample}", result.stdout)
                self.assertIn(f"--out {self.sample.parent}/uniform500_{name}.jsonl", result.stdout)
                self.assertNotIn("narrative.blocks_report", result.stdout)
        self.assertEqual(self.commands.read_text().splitlines().count("uv sync --locked --check"), 3)

    def test_serial_array_rejects_bad_selections_before_generation(self):
        for env in [{"SLURM_ARRAY_TASK_ID": "3"}, {"SLURM_ARRAY_TASK_ID": "0", "MODEL": "other"},
                    {"SLURM_ARRAY_TASK_ID": "1", "BLOCK": "other", "JETS": str(self.sample)}]:
            result = self.launch("scripts/slurm/api_generate.sbatch", **env)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("narrative.orchestrator", result.stdout)
        result = self.launch("scripts/run_generators.sh", "uniform500", ONLY="qwen3.8-27b", API_ONLY="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("API jobs cannot run vLLM", result.stderr)
        self.assertNotIn("narrative.orchestrator", result.stdout)

    def test_vllm_context_windows(self):
        for model, window in [("gpt-oss-120b", "24576"), ("qwen3.8-27b", "16384")]:
            with self.subTest(model=model):
                result = self.launch("-c", 'source scripts/vllm_models.sh && '
                                     'vllm_model "$MODEL" && echo "$SERVE_ARGS"', MODEL=model)
                self.assertEqual(result.returncode, 0, result.stderr)
                flags = result.stdout.split()
                self.assertEqual(flags.count("--max-model-len"), 1)
                self.assertEqual(flags[flags.index("--max-model-len") + 1], window)

    def test_gpu_sample_checked_before_probe(self):
        script = "scripts/slurm/vllm_generate.sbatch"
        result = self.launch(script, MODEL="qwen3.8-27b")
        self.assertEqual(result.returncode, 42, result.stderr)
        self.assertIn("GPU probe", result.stderr)
        self.assertEqual(self.commands.read_text().splitlines()[:2], [
            "uv sync --locked --check",
            "uv sync --locked --check --project envs/vllm",
        ])
        result = self.launch(script, MODEL="gpt-oss-120b", BLOCK="other", JETS=str(self.sample))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Wrong sample", result.stderr)
        self.assertNotIn("GPU probe", result.stderr)
