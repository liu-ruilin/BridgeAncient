import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from shared.common import WORK, dump, jsonl, seed, sha
from data_preparation.form_controls import load_form_assignments
from shared.models import load_model, load_tokenizer, prompt_for
from interventions.run_l14 import DATA, MODELS, frozen, read
from metrics.summarize_interventions import PHENS
from sae_training.topk_ln import TopKSAE

DEPTHS = (2, 5, 7, 8, 11, 14, 17, 20, 24, 27, 28, 32)
TRACE = (5, 7, 14, 20, 27)
OUT = WORK / "outputs" / "layers" / "fixed_l14_projection"


def variant_inputs(tok, model, row):
    text = row["text"]
    prompt = prompt_for(tok, model, text)
    start = prompt.index(text)
    ens = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    positions = [i for i, (a, b) in enumerate(ens["offset_mapping"]) if max(a, start) < min(b, start+len(text))]
    offsets = [(max(ens["offset_mapping"][i][0]-start, 0), min(ens["offset_mapping"][i][1]-start, len(text)))
               for i in positions]
    focus = [i for i, (a, b) in zip(positions, offsets)
             if any(max(a, e["start"]) < min(b, e["end"]) for e in row["focal_evidence"])]
    assert focus and positions
    return ens["input_ids"], positions, offsets, focus


def choose_examples(variants, records):
    examples = {}
    mapping = [row for row in load_form_assignments(DATA, "discovery", variants).values()
               if row["receiver_era"] == "C" and row["state_invariant_order_valid"]]
    for ph in (PHENS[0], PHENS[2], PHENS[3]):
        pool = [m for m in mapping if records[m["record_id"]]["focal_factor"] == ph]
        m = sorted(pool, key=lambda entry: (-min(entry["focus_margins"]), entry["record_id"], entry["receiver_form"]))[0]
        rid, form, high, low = (m[key] for key in ("record_id", "receiver_form", "high_family", "low_family"))
        ids = {"receiver": f"{rid}:C0{form}", "S1_L": f"{rid}:M1{low}",
               "S0_L": f"{rid}:M0{low}", "S0_H": f"{rid}:M0{high}"}
        for vid in ids.values():
            assert vid in variants
        examples[ph] = {"variants": ids, "form_margins": m["focus_margins"]}
    return examples


def normalized_topk(sae, residual):
    normal, _, _ = sae.preprocess(residual)
    values, indices = sae.pre_normalized(normal).topk(sae.k, dim=-1)
    return values.clamp_min(0), indices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    args = ap.parse_args()
    model = args.model
    out = OUT / model
    out.mkdir(parents=True, exist_ok=True)
    if (out / "completed.json").exists():
        return
    _, discovery, checkpoint, _ = frozen(model)
    selection = read(discovery / "selected_features.json")
    tok = load_tokenizer(model)
    test = {v["variant_id"]: v for v in jsonl(DATA / "test" / "variants.jsonl")}
    test_records = {r["record_id"]: r for r in jsonl(DATA / "test" / "records.jsonl")}
    dis = {v["variant_id"]: v for v in jsonl(DATA / "discovery" / "variants.jsonl")}
    dis_records = {r["record_id"]: r for r in jsonl(DATA / "discovery" / "records.jsonl")}
    examples = choose_examples(dis, dis_records) if model == MODELS[0] else {}
    rows = [{"id": vid, "trace": True, "ph": ph, **dis[vid]}
            for ph, ex in examples.items() for vid in ex["variants"].values()]
    rows += [{"id": vid, "trace": False, "ph": test_records[v["record_id"]]["focal_factor"], **v}
             for vid, v in test.items()]
    for row in rows:
        row["ids"], row["text_positions"], row["offsets"], row["focus"] = variant_inputs(tok, model, row)
        source = "M" if row["side"] == "C" or row["trace"] else "C"
        row["sets"] = selection[f"{source}:{row['ph']}"]["budgets"]["32"]
    rows.sort(key=lambda row: (row["trace"], len(row["ids"]), row["id"]))
    assert len(test) == 6448
    seed()
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_lm = load_model(model, torch.float32)
    model_lm.model.layers = torch.nn.ModuleList(model_lm.model.layers[:max(DEPTHS)])
    sae = TopKSAE(k=128).cuda()
    sae.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state"])
    sae.eval().requires_grad_(False)
    stats = np.full((len(DEPTHS), len(test), 7), np.nan, dtype=np.float32)
    trace_values = defaultdict(dict)
    for start in range(0, len(rows), 16):
        batch = rows[start:start+16]
        width = max(len(row["ids"]) for row in batch)
        ids = torch.full((len(batch), width), tok.eos_token_id, dtype=torch.long, device="cuda")
        mask = torch.zeros_like(ids)
        ixs, positions, slices = [], [], []
        for i, row in enumerate(batch):
            ids[i, :len(row["ids"])] = torch.tensor(row["ids"], device="cuda")
            mask[i, :len(row["ids"])] = 1
            chosen = row["text_positions"] if row["trace"] else row["focus"]
            slices.append(slice(len(ixs), len(ixs) + len(chosen)))
            positions.extend(chosen)
            ixs.extend([i]*len(chosen))
        bi = torch.tensor(ixs, device="cuda")
        ti = torch.tensor(positions, device="cuda")
        groups = torch.tensor([[row["sets"]["features"], *row["sets"]["random_sets"]] for row in batch], device="cuda")
        feature_ids = groups[bi]
        ranks = torch.arange(1, sae.k+1, device="cuda").reciprocal()
        def make_hook(depth_index, depth):
            def hook(_mod, _inputs, outputs):
                h = outputs[0] if isinstance(outputs, tuple) else outputs
                vals, indices = normalized_topk(sae, h[bi, ti])
                active = (indices[:, None, None, :] == feature_ids[..., None]) & (vals[:, None, None, :] > 0)
                acts = (active * vals[:, None, None, :]).sum(dim=-1)
                prominence = (active * ranks[None, None, None, :]).sum(dim=-1)
                acts, prominence = acts.cpu().numpy(), prominence.cpu().numpy()
                for i, (row, loc) in enumerate(zip(batch, slices)):
                    a, p = acts[loc], prominence[loc]
                    if row["trace"]:
                        if depth in TRACE:
                            trace_values[row["id"]][str(depth)] = a[:, 0, :3].tolist()
                        continue
                    maxima = a.max(axis=(0, 2))
                    rank_means = p.mean(axis=(0, 2))
                    stats[depth_index, start+i] = [maxima[0], maxima[1:].mean(),
                        rank_means[0], rank_means[1:].mean(), *a[:, 0, :3].mean(0)]
            return hook
        handles = [model_lm.model.layers[depth-1].register_forward_hook(make_hook(index, depth))
                   for index, depth in enumerate(DEPTHS)]
        try:
            with torch.inference_mode():
                model_lm.model(input_ids=ids, attention_mask=mask, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        if start % 1024 == 0:
            print("FIXED_L14_PROJECTION", model, start+len(batch), len(rows), flush=True)
    assert np.isfinite(stats).all()
    ids = {(row["record_id"], row["side"], int(row["state"]), row["form"]): i
           for i, row in enumerate(rows) if not row["trace"]}
    source = {}
    for era in "CM":
        for ph in PHENS:
            matching = [i for i, row in enumerate(rows) if not row["trace"] and row["ph"] == ph and row["side"] == era]
            avg = stats[:, matching, :4].mean(1)
            pairs = []
            for i in matching:
                row = rows[i]
                if int(row["state"]) == 0:
                    j = ids[row["record_id"], era, 1, row["form"]]
                    pairs.append(np.abs(stats[:, i, 4:] - stats[:, j, 4:]))
            source[f"{era}:{ph}"] = {"n_variants": len(matching), "mean_projection": avg.tolist(),
                                     "mean_top3_absolute_state_gap": np.mean(pairs, axis=(0, 2)).tolist()}
    for ph in PHENS:
        cells = [source[f"{era}:{ph}"] for era in "CM"]
        counts = [cell["n_variants"] for cell in cells]
        pooled = np.average([cell["mean_projection"] for cell in cells], axis=0, weights=counts)
        source[f"Both:{ph}"] = {"n_variants": sum(counts), "mean_projection": pooled.tolist()}
    traces = {}
    for row in rows[len(test):]:
        traces[row["id"]] = {"text": row["text"], "evidence": row["focal_evidence"], "offsets": row["offsets"],
                             "tokens": tok.convert_ids_to_tokens([row["ids"][i] for i in row["text_positions"]]),
                             "feature_ids": row["sets"]["features"][:3], "activations": trace_values[row["id"]]}
    np.savez_compressed(out / "variant_metrics.npz", data=stats, variant_ids=[r["id"] for r in rows[:len(test)]], layers=DEPTHS)
    dump(out / "completed.json", {"model": model, "layers": list(DEPTHS),
         "test_variants_sha256": sha(DATA / "test" / "variants.jsonl"), "weights_sha256": sha(checkpoint),
         "metric_order": ["max_selected", "max_random_mean", "reciprocal_rank_selected", "reciprocal_rank_random_mean"],
         "normalization": "one fixed L14 TopK basis, per-token centering and scaling; inactive features have zero reciprocal rank",
         "summary": source, "discovery_examples": examples, "token_traces": traces})
    print("FIXED_L14_PROJECTION_COMPLETE", model, flush=True)


if __name__ == "__main__":
    main()
