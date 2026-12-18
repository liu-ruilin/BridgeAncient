#!/usr/bin/env python


import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from facsae import config as C
from facsae.metrics import (bootstrap_mean_ci, bootstrap_mean_ci_nan, macro,
                            sign_flip_test, sign_flip_test_nan)

METRICS = ["delta_C_o", "delta_M_o", "delta_C_p", "delta_M_p",
           "j_same_o", "j_flip_o", "m_sem_o", "j_same_p", "j_flip_p", "m_sem_p",
           "j_para"]


UNC_METRICS = ["j_same_o_unc", "j_flip_o_unc", "m_sem_o_unc", "j_para_unc"]


STRAT_METRICS = ["m_sem_o_m", "m_sem_o_u", "j_same_o_m", "j_flip_o_m"]


def summarize(arr, n_boot, seed):
    arr = np.asarray(arr, dtype=np.float64)
    m = float(arr.mean())
    lo, hi = bootstrap_mean_ci(arr, n_boot=n_boot, seed=seed)
    return m, lo, hi


def collect(models, layers, n_boot, split="test"):
    res = {}
    for model in models:
        for L in layers:
            p = C.FEAT_DIR / "metrics" / model / f"layer_{L:02d}.pkl"
            if not p.exists():
                print(f"[report] missing {p}")
                continue
            d = pickle.load(open(p, "rb"))
            per_phen = {}
            for ph in C.PHEN_ORDER:
                rec = d["rec"].get(split, {}).get(ph)
                if rec is None:
                    continue
                row = {"n": len(rec["record_ids"]), "pool_size": rec["pool_size"],
                       "phenomenon": ph,
                       "code": C.PHENOMENA[ph][0], "name": C.PHENOMENA[ph][1]}
                for m in METRICS:
                    if m in rec:
                        row[m], row[m + "_lo"], row[m + "_hi"] = summarize(
                            rec[m], n_boot, C.SEED)
                for m in UNC_METRICS:
                    if m in rec:
                        row[m], row[m + "_lo"], row[m + "_hi"] = summarize(
                            rec[m], n_boot, C.SEED)
                for m in STRAT_METRICS:
                    if m in rec and np.isfinite(np.asarray(rec[m], float)).any():
                        a = np.asarray(rec[m], float)
                        row[m] = float(np.nanmean(a))
                        row[m + "_lo"], row[m + "_hi"] = bootstrap_mean_ci_nan(
                            a, n_boot=n_boot, seed=C.SEED)
                        row[m + "_p"] = sign_flip_test_nan(a, n_perm=n_boot,
                                                          seed=C.SEED)[1]
                for k in list(rec.keys()):
                    if k.startswith("rec_delta_"):
                        row[k] = float(np.mean(rec[k]))
                if "m_sem_o" in rec:
                    row["m_sem_o_p"] = sign_flip_test(rec["m_sem_o"], n_perm=n_boot)[1]
                if "m_sem_p" in rec:
                    row["m_sem_p_p"] = sign_flip_test(rec["m_sem_p"], n_perm=n_boot)[1]

                for side in "CM":
                    for form in "op":
                        key = f"delta_{side}_{form}_allfeatures"
                        if key in rec:
                            row[key] = float(np.mean(rec[key]))

                nl = d.get("nulls", {}).get(ph)
                if nl is not None:
                    dobs = 0.5 * (float(np.mean(rec["delta_C_o"])) +
                                  float(np.mean(rec["delta_M_o"])))
                    dnull = np.asarray(nl["delta_null"], dtype=float)
                    row["delta_obs"] = dobs
                    row["delta_null_mean"] = float(dnull.mean())
                    row["delta_null_sd"] = float(dnull.std(ddof=1))
                    row["delta_d"] = ((dobs - dnull.mean()) /
                                      max(dnull.std(ddof=1), 1e-12))
                    row["delta_null_p"] = float(
                        (np.sum(dnull >= dobs) + 1) / (dnull.size + 1))
                    mobs = float(np.mean(rec["m_sem_o"]))
                    mnull = np.asarray(nl["msem_null"], dtype=float)
                    row["msem_obs"] = mobs
                    row["msem_null_mean"] = float(mnull.mean())
                    row["msem_null_sd"] = float(mnull.std(ddof=1))
                    row["msem_d"] = ((mobs - mnull.mean()) /
                                     max(mnull.std(ddof=1), 1e-12))
                    row["msem_null_p"] = float(
                        (np.sum(mnull >= mobs) + 1) / (mnull.size + 1))
                if "char_jaccard_o" in rec:
                    cj = np.asarray(rec["char_jaccard_o"], dtype=float)
                    ms = np.asarray(rec["m_sem_o"], dtype=float)
                    row["char_jaccard_mean"] = float(cj.mean())
                    row["m_sem_char_r"] = (float(np.corrcoef(cj, ms)[0, 1])
                                           if cj.std() > 0 and ms.std() > 0
                                           else float("nan"))

                    if len(cj) >= 12:
                        q = np.quantile(cj, 1 / 3)
                        low = cj <= q
                        if low.sum() >= 3:
                            row["m_sem_lowchar"] = float(ms[low].mean())
                            row["m_sem_lowchar_p"] = sign_flip_test(
                                rec["m_sem_o"][low], n_perm=n_boot)[1]
                per_phen[ph] = row
            res[(model, L)] = {"per_phen": per_phen,
                               "jacc_cap": d.get("jacc_cap"),
                               "empty_span_rate": d.get("empty_span_rate"),
                               "empty_last_rate": d.get("empty_last_rate")}
    return res


def macro_of(per_phen, key):


    vals = [per_phen[ph][key] for ph in C.REPORT_PHEN
            if ph in per_phen and key in per_phen[ph]]
    return float(np.mean(vals)) if vals else float("nan")


def _select_features(d, ph, split_sel="discovery", min_dir=0.05):


    cand = d["candidates"].get(ph)
    rec = d["rec"].get(split_sel, {}).get(ph)
    if cand is None or rec is None or "ps_C" not in rec or not cand["shared"].size:
        return [], None
    pool = cand["shared"]
    s = np.abs(rec["ps_C"] - rec["pn_C"])
    order = np.argsort(-s, kind="stable")
    n_pass = int((s >= min_dir).sum())
    return [{"feature": int(pool[j]), "pos": int(j), "key_disc": float(s[j])}
            for j in order], n_pass


def representative_features(models, layers, out_dir, main_model=None, main_layer=None, top_n=2):
    with (C.FEAT_DIR / "benchmark_texts.jsonl").open(encoding="utf-8") as stream:
        items = [json.loads(line) for line in stream]
    main_cell = (main_model or models[0], main_layer if main_layer is not None else layers[len(layers) // 2])
    rows = []
    for model in models:
        for layer in layers:
            path = C.FEAT_DIR / "metrics" / model / f"layer_{layer:02d}.pkl"
            if not path.exists():
                continue
            with path.open("rb") as stream:
                metrics = pickle.load(stream)
            with np.load(C.FEAT_DIR / model / f"layer_{layer:02d}.npz") as features:
                offsets, ids = features["span_off"], features["span_ids"]
            limit = top_n if (model, layer) == main_cell else 1
            for ph in C.REPORT_PHEN:
                selected, n_pass = _select_features(metrics, ph)
                if not selected:
                    continue
                observations = metrics["rec"]["test"][ph]
                deltas = metrics["phen_feature_delta"]["test"][ph]
                state_effect = np.abs(observations["ps_C"] - observations["pn_C"])
                for item in selected[:limit]:
                    pos, feat = item["pos"], item["feature"]
                    example = next((row["text"] for i, row in enumerate(items)
                                    if row["split"] == "test" and row["phenomenon"] == ph and row["form"] == "o"
                                    and row["side"] == "C" and int(row["state"]) == 1
                                    and feat in ids[offsets[i]:offsets[i + 1]]), None)
                    rows.append({
                        "model": model, "layer": layer, "phenomenon": ph, "feature": feat,
                        "key_disc": item["key_disc"], "ps_C": float(observations["ps_C"][pos]),
                        "pn_C": float(observations["pn_C"][pos]),
                        "delta": {side + "_" + form: float(deltas[side, form][feat]) for side in "CM" for form in "op"},
                        "feat_up_C": float(observations["feat_up_C"][pos]),
                        "feat_dn_C": float(observations["feat_dn_C"][pos]),
                        "max_test_directional_effect": float(state_effect.max()), "pool_size": len(selected),
                        "discovery_pass_count": n_pass, "test_pass_count": int((state_effect >= 0.05).sum()),
                        "example": example,
                    })
    with (out_dir / "representative_features.json").open("w", encoding="utf-8") as stream:
        json.dump(rows, stream, ensure_ascii=False, indent=2)


def macro_ci_strat(models, layers, key, n_boot=2000, seed=C.SEED, split="test"):


    rng = np.random.default_rng(seed)
    out = {}
    for model in models:
        for L in layers:
            p = C.FEAT_DIR / "metrics" / model / f"layer_{L:02d}.pkl"
            if not p.exists():
                continue
            d = pickle.load(open(p, "rb"))
            arrs = []
            for ph in C.REPORT_PHEN:
                rec = d["rec"].get(split, {}).get(ph)
                if rec is None or key not in rec:
                    continue
                a = np.asarray(rec[key], dtype=np.float64)
                a = a[np.isfinite(a)]
                if a.size:
                    arrs.append(a)
            if not arrs:
                continue
            reps = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                reps[b] = float(np.mean([a[rng.integers(0, a.size, a.size)].mean()
                                         for a in arrs]))
            lo, hi = np.quantile(reps, [0.025, 0.975])
            out[(model, L)] = {"obs": float(np.mean([a.mean() for a in arrs])),
                               "lo": float(lo), "hi": float(hi),
                               "n_phen": len(arrs),
                               "n_rec_per_phen": [int(a.size) for a in arrs]}
    return out


def save_controls(res, out_dir):

    rows = []
    for (model, L), d in res.items():
        for ph in C.REPORT_PHEN:
            r = d["per_phen"].get(ph)
            if not r or "delta_obs" not in r:
                continue
            rows.append({k: r.get(k) for k in (
                "code", "name", "delta_obs", "delta_null_mean", "delta_null_sd",
                "delta_d", "delta_null_p", "msem_obs", "msem_null_mean",
                "msem_null_sd", "msem_d", "msem_null_p", "m_sem_char_r",
                "m_sem_lowchar", "m_sem_lowchar_p", "n", "pool_size")}
                | {"model": model, "layer": L})
    json.dump(rows, open(out_dir / "control_summary.json", "w"), indent=2)


def save_direction_summary(models, layers, out_dir):


    rows = []
    for model in models:
        for L in layers:
            p = C.FEAT_DIR / "metrics" / model / f"layer_{L:02d}.pkl"
            if not p.exists():
                continue
            d = pickle.load(open(p, "rb"))
            for ph in C.REPORT_PHEN:
                rec = d["rec"].get("test", {}).get(ph)
                cand = d["candidates"].get(ph)
                if rec is None or cand is None or not cand["shared"].size:
                    continue
                rdisc = d["rec"].get("discovery", {}).get(ph)
                s = rec["ps_C"] - rec["pn_C"]
                j = int(np.argmax(np.abs(s)))
                up = float(rec["feat_up_C"].mean())
                dn = float(rec["feat_dn_C"].mean())


                if rdisc is not None:
                    sd = np.abs(rdisc["ps_C"] - rdisc["pn_C"])
                    jd = int(np.argmax(sd))
                    max_disc, feat_disc = float(sd[jd]), int(cand["shared"][jd])
                    n_disc = int((sd >= 0.05).sum())
                else:
                    max_disc = feat_disc = n_disc = None
                rows.append({
                    "model": model, "layer": L, "code": C.PHENOMENA[ph][0],
                    "pool": int(cand["shared"].size),
                    "delta": float(rec["delta_C_o"].mean() * 100),
                    "max_abs_ps_pn": float(abs(s[j])),
                    "feat": int(cand["shared"][j]),
                    "max_abs_ps_pn_disc": max_disc,
                    "feat_disc": feat_disc,
                    "n_dir_disc": n_disc,
                    "up": up * 100, "dn": dn * 100,
                    "n_dir": int((np.abs(s) >= 0.05).sum()),
                })
    json.dump(rows, open(out_dir / "direction_summary.json", "w"), indent=2)


def save_msem_stratified(models, layers, out_dir):


    rows = []
    for model in models:
        for L in layers:
            p = C.FEAT_DIR / "metrics" / model / f"layer_{L:02d}.pkl"
            if not p.exists():
                continue
            d = pickle.load(open(p, "rb"))
            for ph in C.PHEN_ORDER:
                r = d["rec"].get("test", {}).get(ph)
                if r is None or "m_sem_o_m" not in r:
                    continue
                def _m(key):
                    v = np.asarray(r[key], dtype=np.float64)
                    v = v[np.isfinite(v)]
                    return float(v.mean()) if v.size else float("nan")
                rows.append({
                    "model": model, "layer": L, "code": C.PHENOMENA[ph][0],
                    "phenomenon": ph,
                    "m_sem": _m("m_sem_o"),
                    "m_sem_m": _m("m_sem_o_m"),
                    "m_sem_u": _m("m_sem_o_u"),
                    "j_same_m": _m("j_same_o_m"), "j_flip_m": _m("j_flip_o_m"),
                    "n_m": int(np.isfinite(np.asarray(r["m_sem_o_m"])).sum()),
                    "n_u": int(np.isfinite(np.asarray(r["m_sem_o_u"])).sum()),
                    "n": int(np.isfinite(np.asarray(r["m_sem_o"])).sum()),
                })
    json.dump(rows, open(out_dir / "m_sem_stratified.json", "w"), indent=2)

    def cell(model, L):
        rs = [r for r in rows if r["model"] == model and r["layer"] == L
              and r["phenomenon"] in C.REPORT_PHEN]
        def macro(k):
            v = [r[k] for r in rs if np.isfinite(r[k])]
            return float(np.mean(v)) * 100 if v else float("nan")
        return {"model": model, "layer": L,
                "plain": macro("m_sem"), "matched": macro("m_sem_m"),
                "unmatched": macro("m_sem_u"),
                "n_m": float(np.mean([r["n_m"] for r in rs])) if rs else float("nan"),
                "n_u": float(np.mean([r["n_u"] for r in rs])) if rs else float("nan")}

    cells = [cell(m, L) for m in models for L in layers
             if any(r["model"] == m and r["layer"] == L and
                    r["phenomenon"] in C.REPORT_PHEN for r in rows)]
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(C.SAE_MODELS))
    ap.add_argument("--layers", default="")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--split", default="test")
    ap.add_argument("--main-model", default=None)
    ap.add_argument("--main-layer", type=int, default=None)
    args = ap.parse_args()
    models = args.models.split(",")
    layers = [int(x) for x in args.layers.split(",")] if args.layers else \
        json.load(open(C.OUT_DIR / "layer_lock.json"))["final_layers"]

    summarize_metrics(models, layers, C.OUT_DIR, n_boot=args.n_boot, split=args.split,
                      main_model=args.main_model, main_layer=args.main_layer)


def summarize_metrics(models, layers, out_dir, *, n_boot=10000, split="test", main_model=None, main_layer=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    res = collect(models, layers, n_boot, split=split)
    ci_macro = macro_ci_strat(models, layers, "m_sem_o_m", n_boot=2000, seed=C.SEED, split=split)
    save_controls(res, out_dir)
    save_direction_summary(models, layers, out_dir)
    cells = save_msem_stratified(models, layers, out_dir)
    representative_features(models, layers, out_dir, main_model=main_model, main_layer=main_layer)
    with (out_dir / "m_sem_stratified_macro.json").open("w", encoding="utf-8") as stream:
        json.dump(cells, stream, indent=2)
    caps = {f"{model}|L{layer}": value["jacc_cap"] for (model, layer), value in res.items() if value.get("jacc_cap")}
    with (out_dir / "feature_caps.json").open("w", encoding="utf-8") as stream:
        json.dump(caps, stream, indent=2)

    stats = {}
    for (model, L), d in res.items():
        for ph in C.PHEN_ORDER:
            r = d["per_phen"].get(ph)
            if not r:
                continue
            keys = (["n", "pool_size"] + METRICS + STRAT_METRICS +
                    [m + "_lo" for m in METRICS + STRAT_METRICS] +
                    [m + "_hi" for m in METRICS + STRAT_METRICS] +
                    ["m_sem_o_p", "m_sem_p_p"] +
                    [m + "_p" for m in STRAT_METRICS] +
                    [k for k in r if k.startswith("rec_delta_") or
                     k.endswith("_allfeatures")])
            stats[f"{model}|L{L}|{r['code']}"] = {k: r.get(k) for k in keys}
    json.dump(stats, open(out_dir / "stats_tests.json", "w"), indent=2)
    macro = {(f"{m}|L{L}"): {k: macro_of(d["per_phen"], k)
                             for k in METRICS + STRAT_METRICS + UNC_METRICS}
             for (m, L), d in res.items()}
    for k, v in ci_macro.items():
        macro[f"{k[0]}|L{k[1]}"].update({"m_sem_o_m_ci_lo": v["lo"],
                                          "m_sem_o_m_ci_hi": v["hi"],
                                          "m_sem_o_m_obs": v["obs"],
                                          "m_sem_o_m_n_rec_per_phen": v["n_rec_per_phen"]})
    json.dump(macro, open(out_dir / "macro_numbers.json", "w"), indent=2)


if __name__ == "__main__":
    main()
