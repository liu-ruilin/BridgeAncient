import argparse
from importlib import import_module
import json
from pathlib import Path
import shutil
import sys

from shared.common import dataset_sha256, ROOT, WORK, dump, jsonl, sha

ANALYSIS = ROOT / "Feature Analysis"
BENCHMARK = ANALYSIS / "features" / "benchmark_texts.jsonl"
RUN = WORK / "outputs" / "observational_l14_k128"
FEATURES = RUN / "features"
OBSERVATIONS = RUN / "benchmark"
DATA = ROOT / "data"
LAYER = 14
MODELS = ("Qwen3-8B", "Qwen3-8B-Base")
sys.path[:0] = [str(ANALYSIS), str(ANALYSIS / "scripts")]

from facsae import config
from facsae.data import dense_to_sparse, iter_length_sorted_batches, map_text_to_tokens


def weights(model):
    return WORK / "sae" / (model + "-tokenln-k128") / "layer_14.pt"


def texts_and_tokens(model, items):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(config.MODEL_ROOT / model), local_files_only=True)
    mappings = [map_text_to_tokens(tokenizer, item["text"], item["evidence"],
                                   instruct=config.MODELS[model]["instruct"]) for item in items]
    assert all(m["evidence_pos"] and not m["unmapped_evidence"] for m in mappings)
    return mappings


def prepare():
    from data_preparation.assemble_data import write_rows

    manifest = OBSERVATIONS / "manifest.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    counts = {"discovery": 806, "dev": 402, "test": 806}
    items = []
    for split, expected in counts.items():
        record_file = DATA / split / "records.jsonl"
        variant_file = DATA / split / "variants.jsonl"
        records = {r["record_id"]: r for r in jsonl(record_file)}
        variants = list(jsonl(variant_file))
        assert len(records) == expected and len(variants) == expected * 8
        for row in variants:
            ph = records[row["record_id"]]["focal_factor"]
            assert ph in config.REPORT_PHEN
            items.append({"idx": len(items), "split": split, "record_id": row["record_id"],
                          "phenomenon": ph, "phenomenon_code": config.PHENOMENA[ph][0],
                          "side": row["side"], "state": int(row["state"]),
                          "form": {"A": "o", "B": "p"}[row["form"]], "corpus_form": row["form"],
                          "variant_id": row["variant_id"],
                          "text": row["text"], "evidence": row["focal_evidence"]})
    features = OBSERVATIONS / "features"
    features.mkdir(parents=True, exist_ok=True)
    benchmark = features / BENCHMARK.name
    write_rows(benchmark, items)
    import torch

    signatures = {}
    for model in MODELS:
        trained = json.loads((weights(model).parent / "completed.json").read_text())
        assert (trained["model"], trained["layers"], trained["k"], trained["width"]) == (model, [14], 128, 16384)
        assert trained["per_model_separate_dictionary"] and trained["normalization"] == "per_token_LN"
        checkpoint = torch.load(weights(model), map_location="meta", weights_only=False)
        assert checkpoint["config"]["k"] == 128
        assert tuple(checkpoint["state"]["encoder"].shape) == (16384, 4096)
        assert tuple(checkpoint["state"]["decoder"].shape) == (16384, 4096)
        assert tuple(checkpoint["state"]["raw_mean"].shape) == (4096,)
        maps = texts_and_tokens(model, items)
        signatures[model] = {"weights": str(weights(model)), "weights_sha256": sha(weights(model)),
                             "mapped_texts": len(maps), "max_input_tokens": max(len(m["input_ids"]) for m in maps)}
    dump(manifest, {
        "source_benchmark": str(DATA),
        "dataset_sha256": dataset_sha256(DATA),
        "benchmark_sha256": sha(benchmark),
        "source_preflight": signatures,
        "groups_by_split": counts,
        "observed_texts": len(items),
        "form_mapping": {"o": "A", "p": "B"},
    })
    print("OBSERVATIONS_PREPARED", len(items), flush=True)


def encode_pool(sae, hidden, batch_index, positions, count):
    import torch

    values = sae.encode(hidden[batch_index, positions])
    assert torch.isfinite(values).all()
    pooled = values.new_zeros(count, values.shape[1])
    pooled.scatter_reduce_(0, batch_index[:, None].expand_as(values), values, reduce="amax", include_self=True)
    return pooled.cpu().numpy()


def extract(model, *, layer=LAYER, checkpoint_path=None, directories=None):
    import numpy as np
    import torch
    from sae_training.topk_ln import TopKSAE
    from transformers import AutoModelForCausalLM

    cohorts, unique, indices = [], [], {}
    checkpoint_path = weights(model) if checkpoint_path is None else checkpoint_path
    weights_digest = sha(checkpoint_path)
    if directories is None:
        directories = [OBSERVATIONS]

    for run in directories:
        features = run / "features"
        output = features / model / f"layer_{layer:02d}.npz"
        if output.exists():
            continue
        manifest = json.loads((run / "manifest.json").read_text())
        signature = manifest["source_preflight"][model]
        if "layers" in signature:
            signature = signature["layers"][str(layer)]
        assert weights_digest == signature["weights_sha256"]
        benchmark = features / BENCHMARK.name
        assert sha(benchmark) == manifest["benchmark_sha256"]
        members = []
        for item in jsonl(benchmark):
            key = (item["text"], tuple((e["start"], e["end"]) for e in item["evidence"]))
            i = indices.setdefault(key, len(unique))
            if i == len(unique):
                unique.append(item)
            members.append(i)
        cohorts.append((run, output, members, manifest["benchmark_sha256"]))
    if not cohorts:
        raise FileExistsError(f"All Section 4.1 extractions already exist for {model}")
    maps = texts_and_tokens(model, unique)
    print("SECTION41_UNIQUE_INPUTS", model, len(unique),
          "from", sum(len(members) for _, _, members, _ in cohorts), flush=True)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(6)
    assert torch.cuda.is_available(), "Section 4.1 extraction requires a working GPU"
    device = "cuda:0"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["layer"] == layer and checkpoint["config"]["model"] == model
    sae = TopKSAE(k=checkpoint["config"]["k"])
    sae.load_state_dict(checkpoint["state"])
    del checkpoint
    sae = sae.to(device).eval()
    llm = AutoModelForCausalLM.from_pretrained(
        str(config.MODEL_ROOT / model), local_files_only=True, torch_dtype=torch.float32,
        device_map=device, attn_implementation="sdpa",
    ).eval()
    captured = []

    def hook(_module, _inputs, value):
        captured.append(value[0] if isinstance(value, tuple) else value)

    handle = llm.model.layers[layer-1].register_forward_hook(hook)
    lengths = np.asarray([len(m["input_ids"]) for m in maps])
    rows = {"span": [None] * len(maps), "last": [None] * len(maps)}
    try:
        with torch.inference_mode():
            for counter, batch in enumerate(iter_length_sorted_batches(lengths, token_budget=4096)):
                ids = torch.zeros((len(batch), int(max(lengths[batch]))), dtype=torch.long)
                mask = torch.zeros_like(ids)
                e_rows, e_positions, end_positions = [], [], []
                for i, index in enumerate(batch):
                    mapping = maps[index]
                    tokens = mapping["input_ids"]
                    ids[i, :len(tokens)] = torch.tensor(tokens)
                    mask[i, :len(tokens)] = 1
                    e_rows.extend([i] * len(mapping["evidence_pos"]))
                    e_positions.extend(mapping["evidence_pos"])
                    end_positions.append(mapping["last_text_pos"])
                inputs = dict(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)
                if counter == 0:
                    llm.model(**inputs)
                    full_residual = captured.pop()
                    llm.model.layers = torch.nn.ModuleList(llm.model.layers[:layer])
                    llm.model(**inputs)
                    assert torch.equal(full_residual, captured[0]), "Layer prefix changed observed activations"
                    del full_residual
                    torch.cuda.empty_cache()
                    print("SECTION41_PREFIX_REPLAY_OK", model, flush=True)
                else:
                    llm.model(**inputs)
                assert len(captured) == 1
                residual = captured.pop().float()
                span = encode_pool(sae, residual, torch.tensor(e_rows, device=device),
                                   torch.tensor(e_positions, device=device), len(batch))
                last = encode_pool(sae, residual, torch.arange(len(batch), device=device),
                                   torch.tensor(end_positions, device=device), len(batch))
                for name, pooled in (("span", span), ("last", last)):
                    feature_ids, values, offsets = dense_to_sparse(pooled)
                    for i, index in enumerate(batch):
                        lo, hi = offsets[i:i+2]
                        rows[name][index] = (feature_ids[lo:hi], values[lo:hi])
                if counter % 20 == 0:
                    print("SECTION41_BATCH", model, counter, flush=True)
    finally:
        handle.remove()
    assert all(all(row is not None for row in results) for results in rows.values())
    for run, output, members, benchmark_digest in cohorts:
        data = {}
        for name, results in rows.items():
            feature_ids, values = zip(*(results[i] for i in members))
            data[name + "_ids"] = np.concatenate(feature_ids)
            data[name + "_vals"] = np.concatenate(values)
            data[name + "_off"] = np.r_[0, np.cumsum([len(v) for v in values], dtype=np.int64)]
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = output.with_name(f".layer_{layer:02d}.tmp.npz")
        np.savez_compressed(temp, **data, meta=np.array([json.dumps(dict(
            model=model, layer=layer, d_sae=16384, n_texts=len(members), benchmark_sha256=benchmark_digest,
            weights_sha256=weights_digest, encoder="per-token normalized TopK", prefix_exact_replay=True,
        ))]))
        temp.rename(output)
        print("SECTION41_EXTRACTION_OK", model, len(members), run.name, flush=True)


def compute_cohort(run, layers=(LAYER,)):
    import numpy as np

    features = run / "features"
    manifest = json.loads((run / "manifest.json").read_text())
    for model in MODELS:
        for layer in layers:
            with np.load(features / model / f"layer_{layer:02d}.npz") as shard:
                meta = json.loads(shard["meta"][0])
            assert meta["model"] == model and meta["layer"] == layer
            assert meta["benchmark_sha256"] == manifest["benchmark_sha256"]
            signature = manifest["source_preflight"][model]
            if "layers" in signature:
                signature = signature["layers"][str(layer)]
            assert meta["weights_sha256"] == signature["weights_sha256"]
    config.FEAT_DIR, config.OUT_DIR = features, run
    metrics = import_module("compute_metrics")
    bootstrap = import_module("bootstrap_metrics")
    sys.argv = [sys.argv[0], "--layers", ",".join(map(str, layers)), "--models", ",".join(MODELS)]
    metrics.main()
    bootstrap.summarize_metrics(MODELS, layers, run)
    print("OBSERVATION_METRICS_READY", run.name, flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    extract_args = sub.add_parser("extract")
    extract_args.add_argument("--model", choices=MODELS, required=True)
    sub.add_parser("metrics")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "extract":
        extract(args.model)
    else:
        compute_cohort(OBSERVATIONS)


if __name__ == "__main__":
    main()
