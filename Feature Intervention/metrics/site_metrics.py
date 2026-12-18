import argparse
from pathlib import Path

import numpy as np

from shared.common import dump, sha
from metrics.intervention_metrics import PairedTest
from interventions.run_l14 import MODELS, read
from interventions.site_experiment import CONDITIONS, OUT, archive

DIRECTIONS = {"C": "M → C", "M": "C → M"}
COHORTS = ("K32_S1_L", "all_sae_S1_L", "dense_S1_L")
ENDPOINTS = ("K32_S1_H", "within_K32_S1_L")


def stat(test, logits):
    margins = {key: test.margin(value) for key, value in logits.items()}
    arrays = {key: {name: test.values(margin, key) for name, margin in margins.items()}
              for key in test.units}
    return {era: test.macro(era, arrays) for era in DIRECTIONS}


def archived(model):
    all_levels = {}
    anchor = None
    for layer in (14, 7, 27):
        folder = archive(model, layer)[0]
        test = PairedTest(folder)
        config = read(folder / "completed.json")
        assert (config["model"], config["split"], config["anchor"], config["parents"],
                config["checks"]["next"]) == (model, "test", "focus_and_sentence_end", 806, 12896)
        assert all(v.shape == (12896, 2) and np.isfinite(v).all() for v in test.logs.values())
        if anchor is None:
            anchor = folder
            items, clean = test.items, test.logs["clean"]
        else:
            assert test.items == items and np.array_equal(test.logs["clean"], clean)
            for col in ("dataset_records_sha256", "dataset_variants_sha256", "mapping_sha256"):
                assert config[col] == read(anchor / "completed.json")[col]
        results = stat(test, {key: test.logs[key] for key in COHORTS})
        saved = read(folder / "summary.json")["five_class_macro_by_recipient_era"]
        for era in DIRECTIONS:
            for key in COHORTS:
                actual, expected = results[era][key], saved[era]["results"][key]
                for field in ("R", "R_CI95", "delta_LD"):
                    assert np.allclose(actual[field], expected[field], atol=1e-12, rtol=0), (model, era, layer, key, field)
            results[era]["clean_denom"] = float(np.mean([data[2].mean()
                                                        for (e, _), data in test.units.items() if e == era]))
        all_levels[layer] = results
    return all_levels, PairedTest(anchor)


def additional(model, test):
    folder = OUT / model
    done = folder / "completed.json"
    if not done.is_file():
        return None
    status = read(done)
    checks = status["checks"]
    assert status["split"] == "test" and status["model"] == model
    for layer in (14, 27):
        assert status["input_archives"][str(layer)] == sha(archive(model, layer)[0] / "completed.json")
    assert status["logits_sha256"] == sha(folder / "logits.npz")
    assert checks["next"] == 12896 and checks["clean_logit_max_error"] == 0
    assert set(checks["first_batch_cached_vs_direct"]) == set().union(*CONDITIONS.values())
    assert all(value == 0 for value in checks["first_batch_cached_vs_direct"].values())
    assert len(checks["first_batch_dual_vs_archive"]) == 4
    assert all(value == 0 for value in checks["first_batch_dual_vs_archive"].values())
    with np.load(folder / "logits.npz") as file:
        arrays = {name: file[name] for name in file.files}
    assert set(arrays) == set().union(*CONDITIONS.values())
    assert all(a.shape == (12896, 2) and np.isfinite(a).all() for a in arrays.values())
    return stat(test, arrays)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, default=OUT)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    dest = args.destination
    dest.mkdir(parents=True, exist_ok=True)

    layers, extras = {}, {}
    for model in MODELS:
        layers[model], paired = archived(model)
        extras[model] = additional(model, paired)
    complete = all(extras.values())
    if args.require_complete and not complete:
        raise RuntimeError("New Test logits are incomplete")

    dump(dest / "m3_layer_site_metrics.json", {"archive": layers, "new": extras, "complete": complete})
    if complete:
        endpoints = {model: {era: {key: extras[model][era][key] for key in ENDPOINTS} for era in DIRECTIONS}
                     for model in MODELS}
        dump(dest / "figure3_endpoints.json", endpoints)
    print("METRICS COMPLETE" if complete else "ARCHIVED ROWS VERIFIED", flush=True)


if __name__ == "__main__":
    main()
