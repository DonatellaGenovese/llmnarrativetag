"""Run launchers with a temporary home and no model server or API clients."""
import os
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
        self.env = dict(HOME=str(home), PATH="/usr/bin:/bin", PYTHON=sys.executable,
                        SLURM_SUBMIT_DIR=str(self.repo), CFG=str(config), REPORT="0", WORK=str(home))
        hook = home / "miniconda3/etc/profile.d/conda.sh"
        hook.parent.mkdir(parents=True)
        hook.write_text("""
conda() {
    if [[ "$1" == run ]]; then shift 3; "$@"; fi
}
python() {
    if [[ "$1" == -m ]]; then
        echo "stub $*"
    else
        "$PYTHON" -B "$@"
    fi
}
nvidia-smi() { echo "GPU probe on $JETS" >&2; return 42; }
""")

    def launch(self, script, *args, **env):
        return subprocess.run(["bash", script, *args], cwd=self.repo, env={**self.env, **env},
                              text=True, capture_output=True, timeout=20)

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

    def test_gpu_sample_checked_before_probe(self):
        script = "scripts/slurm/vllm_generate.sbatch"
        result = self.launch(script, MODEL="qwen3.8-27b")
        self.assertEqual(result.returncode, 42, result.stderr)
        self.assertIn(f"GPU probe on {self.sample}", result.stderr)
        result = self.launch(script, MODEL="gpt-oss-120b", BLOCK="other", JETS=str(self.sample))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Wrong sample", result.stderr)
        self.assertNotIn("GPU probe", result.stderr)
