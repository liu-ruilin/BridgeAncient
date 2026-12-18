from collections import defaultdict

import numpy as np
import torch

from shared.common import dump, jsonl
from metrics.intervention_metrics import PairedTest
from interventions.run_l14 import DATA, MODELS, POST, frozen, read
from metrics.summarize_interventions import PHENS


NAMES = ("clean", "K32_S1_H", "K32_S1_L", "K32_S0_L", "random_mean")
CASES = {
    "1a": ("跨形式翻转", MODELS[0], "C", PHENS[:3]),
    "1b": ("跨形式翻转", MODELS[0], "M", PHENS[:3]),
    "2": ("形式依赖边界", MODELS[0], "C", (PHENS[3],)),
    "3": ("选项顺序敏感", MODELS[1], "M", (PHENS[4],)),
}


def choose_cases(p):
    margins = {n: p.margin(p.logs[n]) for n in NAMES[:-1]}
    random_margins = np.stack([p.margin(p.logs[f"random{i}_S1_L"]) for i in range(3)])
    margins["random_mean"] = random_margins.mean(0)
    groups = defaultdict(dict)
    for i, item in enumerate(p.items):
        groups[item["rid"], item["era"], item["state"], item["form"]][item["order"]] = i
    matches = defaultdict(list)
    for key, orders in sorted(groups.items()):
        indices = [orders[i] for i in (0, 1)]
        item = p.items[indices[0]]
        margins_i = {k: v[indices] for k, v in margins.items()}
        clean, high, low, same, random = (margins_i[n] for n in NAMES)
        individual_random = random_margins[:, indices]
        if ((same < 0).all() and (individual_random < 0).all()
                and (clean < 0).all() and (high > 0).all()
                and (low > 0).all() and item["class"] in PHENS[:3]):
            matches["1a" if item["era"] == "C" else "1b"].append((item, margins_i))
        if same.mean() < 0 and (individual_random.mean(1) < 0).all():
            if (clean.mean() < 0 < high.mean() and low.mean() < 0
                    and item["era"] == "C" and item["class"] == PHENS[3]):
                matches["2"].append((item, margins_i))
            if (clean.min() < 0 < clean.max() and clean.mean() < 0 and high.mean() < 0
                    and low.mean() < 0 and item["era"] == "M" and item["class"] == PHENS[4]):
                matches["3"].append((item, margins_i))
    return matches


def max_cosine(decoder, a, b):
    if not a or not b:
        return None
    a, b = np.asarray(a), np.asarray(b)
    cos = decoder[a] @ decoder[b].T
    cos[a[:, None] == b[None, :]] = -np.inf
    best = np.concatenate((cos.max(0), cos.max(1)))
    return float(best[np.isfinite(best)].mean()) if np.isfinite(best).any() else None


def geometry(selected, weight):
    decoder = torch.load(weight, map_location="cpu", weights_only=True)["state"]["decoder"].float().numpy()
    lengths = np.linalg.norm(decoder, axis=1)
    assert decoder.shape[0] == 16384 and (lengths > 0).all()
    decoder /= lengths[:, None]
    results = {}
    for ph in PHENS:
        c, m = (selected[f"{era}:{ph}"]["budgets"]["32"] for era in "CM")
        fc, fm = c["features"], m["features"]
        overlap = set(fc) & set(fm)
        ic, im = ([i for i, fid in enumerate(f) if fid not in overlap] for f in (fc, fm))
        selected_cos = max_cosine(decoder, [fc[i] for i in ic], [fm[i] for i in im])
        random_cos = [max_cosine(decoder, [rc[i] for i in ic], [rm[i] for i in im])
                      for rc, rm in zip(c["random_sets"], m["random_sets"])]
        results[ph] = {"overlap": len(overlap), "selected": selected_cos, "random_repeats": random_cos,
                       "random": float(np.mean(random_cos)) if all(v is not None for v in random_cos) else None}
    return results


def main():
    out = POST / "tables"
    mapping = {(v["record_id"], v["receiver_era"], v["receiver_form"]): v
               for v in jsonl(DATA / "form_assignments.jsonl") if v["split"] == "test"}
    models, geos, examples = {}, {}, {}
    for model in MODELS:
        formal, selection, weight = frozen(model)[:3]
        models[model] = choose_cases(PairedTest(formal))
        geos[model] = geometry(read(selection / "selected_features.json"), weight)

    for kind, (name, model, era, allowed) in CASES.items():
        pool = [(item, vals) for item, vals in models[model][kind]
                if item["era"] == era and item["class"] in allowed]
        if not pool:
            examples[kind] = {"eligible": 0}
            continue
        item, values = pool[0]
        rid, state, form = item["rid"], item["state"], item["form"]
        match = mapping[rid, era, form]
        other = match["donor_era"]
        high, low = match["high_family"], match["low_family"]
        ids = {"受体": item["vid"], "S1-H": f"{rid}:{other}{1-state}{high}",
               "S1-L": f"{rid}:{other}{1-state}{low}", "S0-L": f"{rid}:{other}{state}{low}"}
        examples[kind] = {"model": model, "eligible": len(pool), "item": item, "variant_ids": ids,
                          "logit_difference_by_order": {k: v.tolist() for k, v in values.items()}}
    dump(out / "case_examples.json", examples)
    dump(out / "decoder_geometry.json", geos)
    print("CASES_AND_GEOMETRY_READY", out, flush=True)


if __name__ == "__main__":
    main()
