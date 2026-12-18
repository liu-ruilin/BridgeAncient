import argparse
from pathlib import Path

import numpy as np

from shared.common import ROOT, WORK, dump, sha
from interventions.run_l14 import DATA, MODELS, read
from shared.models import EXTENSION_LAYERS, corpus_directory
from evaluation.preflight_extensions import EXTENSIONS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=(*MODELS, *EXTENSIONS))
    ap.add_argument("--extension-layer", type=int, choices=(13,14,16,19))
    args = ap.parse_args()
    model = args.model
    extension = model in EXTENSIONS
    if extension:
        layer = args.extension_layer
        assert layer in EXTENSION_LAYERS[model]
        layers = (layer,)
        tag = f"-tokenln-k128-l{layer}"
        run = f"extension_l{layer}_dev"
        root = WORK / "outputs" / "extensions"
    else:
        assert args.extension_layer is None
        layers = (7,27)
        tag = "-tokenln-k128-l7-l27"
        run = "l7_l27_dev"
        root = WORK / "outputs" / "layers"
    dev = WORK / "outputs" / f"quality_{run}_{model}"
    result = read(dev / "report.json")
    assert result["model"] == model and result["sae_k"] == 128
    assert result["parents"] == 402 and result["readouts"] == 6432
    for kind in ("records", "variants"):
        assert result[f"dataset_{kind}_sha256"] == sha(DATA / f"dev/{kind}.jsonl")
    reference = model if not extension else MODELS[0]
    frozen = read(WORK / "sae" / f"{reference}-tokenln-k128/completed.json")
    candidate = read(WORK / "sae" / f"{model}{tag}/completed.json")
    assert candidate["layers"] == list(layers)
    corpus = ROOT / "SAE-T" / corpus_directory(model)
    assert candidate["corpus_manifest_sha256"] == sha(corpus / "manifest.json")
    for key in ("seed", "width", "k", "batch", "budget_tokens", "normalization", "era_balance",
                "dtype", "unique_token_positions_per_era"):
        assert frozen[key] == candidate[key], key
    by_layer = {}
    with np.load(dev / "logits.npz") as logs:
        assert all(logs[name].shape == (6432, 2) and np.isfinite(logs[name]).all() for name in logs.files)
        for layer in layers:
            assert np.array_equal(logs["clean"], logs[f"L{layer}_zero_write"])
            entry = result["layers"][str(layer)]
            assert entry["zero_write_max_abs"] == 0
            metrics = entry["metrics"]["all"]
            ce = metrics["CE_recovery"]
            drop = metrics["accuracy_drop_pp"]
            dense = metrics["dense_same_era_delta_LD"]
            full = metrics["all_sae_same_era_delta_LD"]
            by_layer[str(layer)] = {
                "technical_validation_passed": True,
                "accuracy_drop_pp": drop, "CE_recovery": ce,
                "dense_same_era_delta_LD": dense, "all_sae_same_era_delta_LD": full,
                "all_sae_over_dense": full / dense if dense > 0 else None,
                "dev_fidelity_targets_met": bool(drop <= 1 and ce is not None and ce >= .9 and dense > 0 and full > 0),
            }
    output = root / (f"dev_gate_{model}_l{layers[0]}.json" if extension else f"dev_gate_{model}.json")
    dump(output, {"model": model, "report": str(dev / "report.json"),
                  "prior_engineering_targets": {"accuracy_drop_pp_max": 1, "CE_recovery_min": .9},
                  "layers": by_layer})
    print("DEV_GATE_RECORDED", output, by_layer, flush=True)


if __name__ == "__main__":
    main()
