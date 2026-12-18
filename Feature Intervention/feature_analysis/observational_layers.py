import argparse
import shutil

from shared.common import dataset_sha256, WORK, dump, sha
from interventions.run_l14 import DATA, MODELS, read
from feature_analysis.observational_l14 import BENCHMARK, OBSERVATIONS, extract, compute_cohort, weights

OUT = WORK / "outputs/layers/observational_topk"
TAG = "-tokenln-k128-l7-l27"
LAYERS = (7, 14, 27)


def weight(model, layer):
    if layer == 14:
        return weights(model)
    return WORK / "sae" / (model + TAG) / f"layer_{layer:02d}.pt"


def prepare():
    source = read(OBSERVATIONS / "manifest.json")
    features = OUT / "features"
    features.mkdir(parents=True, exist_ok=True)
    benchmark = features / BENCHMARK.name
    if not benchmark.exists():
        tmp = benchmark.with_suffix(".tmp")
        shutil.copyfile(OBSERVATIONS / "features" / BENCHMARK.name, tmp)
        tmp.replace(benchmark)
    assert sha(benchmark) == source["benchmark_sha256"]
    assert dataset_sha256(DATA) == source["dataset_sha256"]
    signatures = {}
    for model in MODELS:
        signatures[model] = {"layers": {}}
        dst = features / model / "layer_14.npz"
        dst.parent.mkdir(exist_ok=True)
        l14 = OBSERVATIONS / "features" / model / dst.name
        if not dst.exists():
            dst.symlink_to(l14)
        assert dst.resolve() == l14.resolve()
        for layer in LAYERS:
            checkpoint = weight(model, layer)
            if checkpoint.exists():
                signatures[model]["layers"][str(layer)] = {"weights_sha256": sha(checkpoint), "weights": str(checkpoint)}
    return {**source, "source_preflight": signatures, "layers": list(LAYERS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract-model", choices=MODELS)
    ap.add_argument("--layer", type=int, choices=(7, 27))
    args = ap.parse_args()

    if args.extract_model:
        model, layer = args.extract_model, args.layer
        assert layer is not None
        lane = OUT / f"staging_{model}_l{layer}"
        (lane / "features").mkdir(parents=True, exist_ok=True)
        benchmark = lane / "features" / BENCHMARK.name
        if not benchmark.exists():
            benchmark.symlink_to(OBSERVATIONS / "features" / BENCHMARK.name)
        source = read(OBSERVATIONS / "manifest.json")
        assert sha(benchmark) == source["benchmark_sha256"]
        manifest = {**source, "source_preflight": {
            model: {"weights_sha256": sha(weight(model, layer))}}}
        dump(lane / "manifest.json", manifest)
        dst = lane / "features" / model / f"layer_{layer:02d}.npz"
        if not dst.exists():
            extract(model, layer=layer, checkpoint_path=weight(model, layer), directories=[lane])
        return
    assert args.layer is None
    manifest = prepare()
    for model in MODELS:
        assert set(manifest["source_preflight"][model]["layers"]) == set(map(str, LAYERS))
        for layer in (7, 27):
            file = f"layer_{layer:02d}.npz"
            source = OUT / f"staging_{model}_l{layer}" / "features" / model / file
            assert source.is_file()
            dst = OUT / "features" / model / file
            if not dst.exists():
                dst.symlink_to(source)
            assert dst.resolve() == source.resolve()
    dump(OUT / "manifest.json", manifest)
    compute_cohort(OUT, LAYERS)


if __name__ == "__main__":
    main()
