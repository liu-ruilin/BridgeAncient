import argparse
import fcntl
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from shared.common import MODEL_ROOT, dump, jsonl, sha
from metrics.intervention_metrics import PairedTest
from interventions.run_l14 import DATA, MODELS, POST, frozen, read
from metrics.summarize_interventions import BOOTSTRAPS, PHENS, interval


def score(model_name):
    model_dir = str(MODEL_ROOT / model_name)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    variants = [v for v in jsonl(DATA / "test" / "variants.jsonl") if v["side"] == "C"]
    inputs = [(v, tok.encode(v["text"], add_special_tokens=False)) for v in variants]
    inputs.sort(key=lambda pair: len(pair[1]))
    assert len(inputs) == 3224 and all(len(ids) >= 2 for _, ids in inputs)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map="cuda", attn_implementation="sdpa"
    ).eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    parent = defaultdict(list)
    with torch.inference_mode():
        for i in range(0, len(inputs), 8):
            batch = inputs[i:i + 8]
            width = max(len(ids) for _, ids in batch)
            x = torch.full((len(batch), width), pad, dtype=torch.long, device="cuda")
            mask = torch.zeros_like(x)
            for j, (_, ids) in enumerate(batch):
                x[j, :len(ids)] = torch.tensor(ids, device="cuda")
                mask[j, :len(ids)] = 1
            logits = model(input_ids=x, attention_mask=mask, use_cache=False).logits[:, :-1].float()
            nll = torch.logsumexp(logits, dim=-1) - logits.gather(-1, x[:, 1:, None]).squeeze(-1)
            for j, (v, ids) in enumerate(batch):
                value = float(nll[j, :len(ids) - 1].mean())
                assert np.isfinite(value), v["variant_id"]
                parent[v["record_id"]].append((v["variant_id"], value))
    assert len(parent) == 806 and all(len(rows) == 4 for rows in parent.values())
    return {
        "variants_sha256": sha(DATA / "test" / "variants.jsonl"),
        "scoring": "mean of four classical state/form variant means of next-token NLL, without prompt or first token",
        "model": model_name,
        "parent_mean_nll": {rid: float(np.mean([value for _, value in rows])) for rid, rows in parent.items()},
        "variant_mean_nll": {vid: value for rows in parent.values() for vid, value in rows},
    }


def sliced_results(test, scores):
    rids = sorted(scores, key=lambda rid: (scores[rid], rid))
    assert len(rids) == 806 and set(rids) == set(test.clusters)
    low = set(rids[:403])
    clusters = sorted(set(test.clusters.values()))
    index = {cluster: j for j, cluster in enumerate(clusters)}
    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)), size=BOOTSTRAPS)
    margin = test.margin(test.logs["K32_S1_L"])
    rows = {}
    for era in "CM":
        point, draw, stable, counts = [[], []], [[], []], [True, True], [[], []]
        for ph in PHENS:
            key = (era, ph)
            ids = test.units[key][0]
            values = test.values(margin, key)[:, :2]
            for i in range(2):
                selected = [j for j, rid in enumerate(ids) if (rid in low) == (i == 0)]
                counts[i].append(len(selected))
                if not selected:
                    stable[i] = False
                    point[i].append(np.nan)
                    draw[i].append(np.full(BOOTSTRAPS, np.nan))
                    continue
                cells = values[selected]
                mean = cells.mean(0)
                sample = weights[:, [index[test.clusters[ids[j]]] for j in selected]]
                total = sample.sum(1)
                boot = np.divide(sample @ cells, total[:, None],
                                 out=np.full((BOOTSTRAPS, 2), np.nan), where=total[:, None] > 0)
                finite = np.isfinite(boot[:, 1])
                stable[i] &= bool(finite.any() and mean[1] > 0 and np.quantile(boot[finite, 1], .025) > 0)
                point[i].append(mean[0] / mean[1] if mean[1] != 0 else np.nan)
                draw[i].append(np.divide(boot[:, 0], boot[:, 1], out=np.full(BOOTSTRAPS, np.nan), where=boot[:, 1] != 0))
        a, b = (np.mean(c, axis=0) for c in draw)
        rows[era] = {
            "low": {"R": float(np.mean(point[0])) if stable[0] else None, "CI": interval(a) if stable[0] else None, "counts": counts[0]},
            "high": {"R": float(np.mean(point[1])) if stable[1] else None, "CI": interval(b) if stable[1] else None, "counts": counts[1]},
            "difference_pp": float(100 * (np.mean(point[0]) - np.mean(point[1]))) if all(stable) else None,
            "difference_pp_CI": interval(100 * (a - b)) if all(stable) else None,
        }
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    args = ap.parse_args()
    out = POST / "tables"
    path = out / f"classical_sentence_ppl_{args.model}.json"
    if path.exists():
        nll = read(path)
        assert nll["variants_sha256"] == sha(DATA / "test" / "variants.jsonl")
    else:
        nll = score(args.model)
        dump(path, nll)
    for model in MODELS:
        if not (out / f"classical_sentence_ppl_{model}.json").exists():
            return
    with (out / "classical_ppl_metrics.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        compute_slices(out)


def compute_slices(out):
    all_rows = {model: sliced_results(PairedTest(frozen(model)[0]),
                 read(out / f"classical_sentence_ppl_{model}.json")["parent_mean_nll"]) for model in MODELS}
    dump(out / "classical_sentence_ppl_slices.json", all_rows)


if __name__ == "__main__":
    main()
