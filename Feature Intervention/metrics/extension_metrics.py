import argparse

from shared.common import WORK, dump, sha
from shared.models import MODEL_ROOT
from interventions.run_l14 import DATA, MODELS, POST, frozen, read


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intern-layer", type=int, choices=(13, 19))
    args = ap.parse_args()
    outputs = WORK / "outputs"
    extensions = outputs / "extensions"
    decision = extensions / "internlm_layer.json"
    selected = read(decision)["layer"] if decision.exists() else args.intern_layer
    if args.intern_layer is not None:
        assert selected == args.intern_layer
    new_models = {"Xunzi-Qwen3-8B": 14, "internlm3-8b-instruct": selected}
    glm = "GLM-4-9B-0414"
    if (extensions / "preflight" / f"{glm}.json").is_file():
        new_models[glm] = 16
    results = {}
    for model, layer in {**{m: 14 for m in MODELS}, **new_models}.items():
        depth = read(MODEL_ROOT / model / "config.json")["num_hidden_layers"]
        if model in MODELS:
            folder = frozen(model)[0]
        else:
            folder = outputs / f"intervention_extension_l{layer}_test_{model}" if layer else None
        if not folder or not (folder / "summary.json").is_file():
            continue
        cfg = read(folder / "completed.json")
        assert cfg["model"] == model and cfg["split"] == "test"
        assert cfg["dataset_variants_sha256"] == sha(DATA / "test/variants.jsonl")
        assert cfg["parents"] == 806 and cfg["readouts"] == 12896
        results[model] = read(folder / "summary.json")
        results[model]["layer"] = layer
        results[model]["relative_depth"] = layer / depth
    dump(POST / "tables" / "cross_model_per_class.json",
         {model: {key: row[key] for key in ("layer", "relative_depth", "rows", "paired_comparisons")}
          for model, row in results.items()})


if __name__ == "__main__":
    main()
