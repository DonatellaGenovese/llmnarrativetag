"""Recompute the frozen sample's observables without writing feature tables."""
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from narrative.report_validation import read_sample
from surrogate.observables_top import compute_observables_table


def main():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "narrative/configs/narrative_top.yaml").read_text())
    sample = read_sample(root / config["outputs"]["narratives"] / "uniform500_jets.json")
    keys = sample["observables"]
    rows = np.array(sample["jets"])
    expected = pq.read_table(root / config["inputs"]["features"], columns=["jet_id", *keys])
    reference = expected.take(rows).to_pandas()
    if reference.jet_id.tolist() != [d["jet_id"] for d in sample["diagnostics"]]:
        raise SystemExit("Feature IDs differ from the frozen sample")

    # The full set of constituent arrays is too large for the login node.
    dataset = pq.ParquetFile(root / "particle_transformer/datasets/TopLandscape/test_file.parquet")
    cols = ["part_px", "part_py", "part_pz", "part_energy", "jet_pt", "jet_mass"]
    selected = {}
    offset = 0
    for batch in dataset.iter_batches(batch_size=2048, columns=cols, use_threads=False):
        local = rows[(rows >= offset) & (rows < offset + len(batch))] - offset
        if local.size:
            selected.update(zip(local + offset, batch.take(local).to_pylist()))
        offset += len(batch)
    if len(selected) != len(rows):
        raise SystemExit("Missing constituents for one or more sample rows")
    arrays = [[selected[i][col] for i in rows] for col in cols]
    actual = compute_observables_table(*arrays, show_progress=False)
    for name in keys:
        np.testing.assert_array_equal(actual[name], reference[name].to_numpy(), err_msg=name)
    print(f"Exact match for {len(keys)} observables on all {len(rows)} jets")


if __name__ == "__main__":
    main()
