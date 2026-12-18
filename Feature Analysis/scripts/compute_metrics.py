#!/usr/bin/env python


import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from facsae import config as C
from facsae.metrics import (activity_frequency, frequency_cap_mask,
                            rowwise_jaccard)


def build_index(items):
    pos = {}
    for it in items:
        pos[(it["split"], it["record_id"], it["side"], int(it["state"]),
             it["form"])] = it["idx"]
    records = {}
    for split in C.SPLITS:
        for ph in C.PHEN_ORDER:
            rids = sorted({it["record_id"] for it in items
                           if it["split"] == split and it["phenomenon"] == ph})
            if rids:
                records[(split, ph)] = rids
    return pos, records


def load_dense(path, n_texts, d_sae):
    z = np.load(path)
    span = np.zeros((n_texts, d_sae), dtype=bool)
    so = z["span_off"]
    ids = z["span_ids"]
    for i in range(n_texts):
        span[i, ids[so[i]:so[i + 1]]] = True
    last = np.zeros((n_texts, d_sae), dtype=bool)
    lo = z["last_off"]
    lids = z["last_ids"]
    for i in range(n_texts):
        last[i, lids[lo[i]:lo[i + 1]]] = True
    return span, last


def char_jaccard(a, b):

    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def jacc_pairs(last, pos, rids, split, a, b):

    ia = np.array([pos[(split, r, a[0], a[1], a[2])] for r in rids])
    ib = np.array([pos[(split, r, b[0], b[1], b[2])] for r in rids])
    return rowwise_jaccard(last[ia], last[ib])


def jacc_pairs_matched(last, pos, rids, split, a, b, lct):


    ia = np.array([pos[(split, r, a[0], a[1], a[2])] for r in rids])
    ib = np.array([pos[(split, r, b[0], b[1], b[2])] for r in rids])
    j = rowwise_jaccard(last[ia], last[ib])
    m = lct[ia] == lct[ib]
    return j, m


def last_content_token_ids(texts, model_path):

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    out = np.full(len(texts), -1, dtype=np.int64)
    for i, t in enumerate(texts):
        body = t.rstrip("。？！.!?")
        ids = tok(body, add_special_tokens=False)["input_ids"]
        if ids:
            out[i] = ids[-1]
    return out


def _strat_mean(pair_js, pair_ms, want_matched):


    num = np.zeros_like(pair_js[0], dtype=np.float64)
    cnt = np.zeros_like(pair_js[0], dtype=np.int64)
    for j, m in zip(pair_js, pair_ms):
        sel = m if want_matched else ~m
        num += np.where(sel, j, 0.0)
        cnt += sel.astype(np.int64)
    out = np.full(num.shape, np.nan)
    ok = cnt > 0
    out[ok] = num[ok] / cnt[ok]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(C.SAE_MODELS))
    ap.add_argument("--layers", default="")
    ap.add_argument("--top-k", type=int, default=100)
    ap.add_argument("--min-nonzero", type=int, default=10)
    ap.add_argument("--feat-max-freq", type=float, default=0.95,
                    help="drop features active on more than this fraction of "
                         "Discovery texts before the set comparison; 1.0 disables")
    ap.add_argument("--out-subdir", default="metrics")
    ap.add_argument("--n-perm", type=int, default=200,
                    help="permutations for the random-feature / shuffled-pair nulls")
    ap.add_argument("--tokenizer", default=str(C.MODEL_ROOT / "Qwen3-8B-Base"),
                    help="tokenizer used only to identify the token adjacent to the "
                         "pooled position (stratification variable)")
    args = ap.parse_args()

    if args.layers:
        layers = [int(x) for x in args.layers.split(",")]
    else:
        layers = json.load(open(C.OUT_DIR / "layer_lock.json"))["final_layers"]
    items = [json.loads(l) for l in
             open(C.FEAT_DIR / "benchmark_texts.jsonl", encoding="utf-8")]
    pos, records = build_index(items)
    texts = [it["text"] for it in items]
    n_texts = len(items)
    lct = last_content_token_ids(texts, args.tokenizer)
    disc_idx = np.array([i for i, it in enumerate(items)
                         if it["split"] == "discovery"], dtype=np.int64)
    print(f"[metrics] last content token resolved for "
          f"{int((lct >= 0).sum())}/{n_texts} texts ({len(np.unique(lct))} distinct)")
    print(f"[metrics] constant-feature cap estimated on "
          f"{disc_idx.size} Discovery texts, max_freq={args.feat_max_freq}")

    for model in args.models.split(","):
        for L in layers:
            src = C.FEAT_DIR / model / f"layer_{L:02d}.npz"
            if not src.exists():
                print(f"[metrics] missing {src}, skip")
                continue
            d_sae = int(json.loads(np.load(src)["meta"][0])["d_sae"])
            span, last = load_dense(src, n_texts, d_sae)


            freq_disc = activity_frequency(last[disc_idx])
            keep = frequency_cap_mask(freq_disc, args.feat_max_freq)
            last_j = last[:, keep]
            print(f"[metrics] {model} L{L}: span_mean={span.sum(1).mean():.1f} "
                  f"last_mean={last.sum(1).mean():.1f} "
                  f"empty_span={(span.sum(1)==0).mean():.3f}", flush=True)
            print(f"[metrics] {model} L{L}: kept {int(keep.sum())}/{d_sae} features "
                  f"for the Jaccard family (dropped {int((~keep).sum())} with "
                  f"Discovery frequency > {args.feat_max_freq}); mean |F| "
                  f"{last.sum(1).mean():.1f} -> {last_j.sum(1).mean():.1f}", flush=True)

            out = {"model": model, "layer": L, "d_sae": d_sae, "top_k": args.top_k,
                   "min_nonzero": args.min_nonzero,
                   "jacc_cap": {"max_freq": args.feat_max_freq,
                                "n_kept": int(keep.sum()),
                                "n_dropped": int((~keep).sum()),
                                "mean_set_size_full": float(last.sum(1).mean()),
                                "mean_set_size_capped": float(last_j.sum(1).mean()),
                                "estimated_on": "discovery"},
                   "empty_span_rate": float((span.sum(1) == 0).mean()),
                   "empty_last_rate": float((last.sum(1) == 0).mean()),
                   "delta_all": {}, "delta_phen_mean": {}, "nonzero": {},
                   "candidates": {}, "rec": {}, "phen_feature_delta": {}}


            for ph in C.PHEN_ORDER:
                rids = records.get(("discovery", ph))
                if not rids:
                    continue
                conds = [("C", 0, "o"), ("C", 1, "o"), ("C", 0, "p"), ("C", 1, "p"),
                         ("M", 0, "o"), ("M", 1, "o"), ("M", 0, "p"), ("M", 1, "p")]
                idxs = np.array([[pos[("discovery", r, s, st, f)] for r in rids]
                                 for s, st, f in conds])
                cnt = span[idxs.reshape(-1)].sum(axis=0)
                A0 = span[np.array([pos[("discovery", r, "C", 0, "o")] for r in rids])]
                A1 = span[np.array([pos[("discovery", r, "C", 1, "o")] for r in rids])]
                dC = np.abs(A1.astype(np.int8) - A0.astype(np.int8)).mean(axis=0)
                A0m = span[np.array([pos[("discovery", r, "M", 0, "o")] for r in rids])]
                A1m = span[np.array([pos[("discovery", r, "M", 1, "o")] for r in rids])]
                dM = np.abs(A1m.astype(np.int8) - A0m.astype(np.int8)).mean(axis=0)

                elig = cnt >= args.min_nonzero
                def top(d):
                    cand = np.flatnonzero(elig)
                    order = cand[np.argsort(-d[cand], kind="stable")]
                    return order[:args.top_k]
                tC, tM = top(dC), top(dM)
                shared = np.intersect1d(tC, tM)
                out["candidates"][ph] = {
                    "top_C": tC, "top_M": tM, "shared": shared,
                    "C_only": np.setdiff1d(tC, tM), "M_only": np.setdiff1d(tM, tC),
                    "delta_C_o": dC, "delta_M_o": dM,
                    "n_eligible": int(elig.sum()), "n_atoms": int(len(rids)),
                    "pool_kind": "shared" if shared.size else "union",
                }
                print(f"[metrics] {model} L{L} {ph}: eligible={int(elig.sum())} "
                      f"shared={shared.size} C_only={out['candidates'][ph]['C_only'].size} "
                      f"M_only={out['candidates'][ph]['M_only'].size}", flush=True)


            for split in C.SPLITS:
                delta_all = {}

                rids_all = sorted({it["record_id"] for it in items if it["split"] == split})
                if not rids_all:
                    continue
                for side in "CM":
                    for form in "op":
                        i0 = np.array([pos[(split, r, side, 0, form)] for r in rids_all])
                        i1 = np.array([pos[(split, r, side, 1, form)] for r in rids_all])
                        diff = np.abs(span[i1].astype(np.int8) - span[i0].astype(np.int8))
                        delta_all[(side, form)] = diff.mean(axis=0)
                        if split == "discovery":
                            out["nonzero"].setdefault(split, {})[(side, form)] = \
                                span[i0].sum(axis=0) + span[i1].sum(axis=0)
                out["delta_all"][split] = delta_all

                out["delta_phen_mean"][split] = {}
                out["phen_feature_delta"][split] = {}
                out["rec"][split] = {}
                for ph in C.PHEN_ORDER:
                    rids = records.get((split, ph))
                    if not rids:
                        continue
                    cand = out["candidates"].get(ph)
                    if cand is None:
                        continue
                    pool = cand["shared"] if cand["shared"].size else \
                        np.union1d(cand["top_C"], cand["top_M"])
                    rec = {"record_ids": rids, "n_atoms": len(rids),
                           "pool_size": int(pool.size), "phenomenon": ph}
                    phen_delta = {}
                    for side in "CM":
                        for form in "op":
                            i0 = np.array([pos[(split, r, side, 0, form)] for r in rids])
                            i1 = np.array([pos[(split, r, side, 1, form)] for r in rids])
                            diff = np.abs(span[i1].astype(np.int8) -
                                          span[i0].astype(np.int8))
                            rec[f"delta_{side}_{form}"] = diff[:, pool].mean(axis=1)
                            rec[f"delta_{side}_{form}_allfeatures"] = diff.mean(axis=1)
                            phen_delta[(side, form)] = diff.mean(axis=0)
                    out["phen_feature_delta"][split][ph] = {
                        k: v.astype(np.float32) for k, v in phen_delta.items()}


                    for side in "CM":
                        i0 = np.array([pos[(split, r, side, 0, "o")] for r in rids])
                        i1 = np.array([pos[(split, r, side, 1, "o")] for r in rids])
                        B0 = span[i0][:, pool].astype(np.float32)
                        B1 = span[i1][:, pool].astype(np.float32)
                        rec[f"delta_up_{side}_o"] = (B1 * (1 - B0)).mean(axis=1)
                        rec[f"delta_dn_{side}_o"] = (B0 * (1 - B1)).mean(axis=1)
                        rec[f"ps_{side}"] = B1.mean(axis=0)
                        rec[f"pn_{side}"] = B0.mean(axis=0)


                        rec[f"feat_up_{side}"] = (B1 * (1 - B0)).mean(axis=0)
                        rec[f"feat_dn_{side}"] = (B0 * (1 - B1)).mean(axis=0)

                    cj = np.array([
                        char_jaccard(texts[pos[(split, r, "C", 0, "o")]],
                                     texts[pos[(split, r, "M", 0, "o")]])
                        for r in rids], dtype=np.float32)
                    rec["char_jaccard_o"] = cj
                    out["delta_phen_mean"][split][ph] = {
                        k: float(v.mean()) for k, v in phen_delta.items()}

                    for pname, pids in (("C_only", cand["C_only"]), ("M_only", cand["M_only"])):
                        if pids.size == 0:
                            continue
                        for side in "CM":
                            i0 = np.array([pos[(split, r, side, 0, "o")] for r in rids])
                            i1 = np.array([pos[(split, r, side, 1, "o")] for r in rids])
                            d = np.abs(span[i1].astype(np.int8) - span[i0].astype(np.int8))
                            rec[f"rec_delta_{pname}_{side}"] = d[:, pids].mean(axis=1)


                    so = [("C", 0, "o"), ("M", 0, "o")], [("C", 1, "o"), ("M", 1, "o")]
                    fo = [("C", 0, "o"), ("M", 1, "o")], [("C", 1, "o"), ("M", 0, "o")]
                    sp = [("C", 0, "p"), ("M", 0, "p")], [("C", 1, "p"), ("M", 1, "p")]
                    fp = [("C", 0, "p"), ("M", 1, "p")], [("C", 1, "p"), ("M", 0, "p")]

                    for sfx, mat in (("", last_j), ("_unc", last)):
                        def _two(a, b, mat=mat):
                            return jacc_pairs_matched(mat, pos, rids, split, a, b, lct)

                        def _pairs(spec, _t=_two):
                            js, ms = zip(*(_t(a, b) for a, b in spec))
                            return list(js), list(ms)

                        js_o_js, js_o_m = _pairs(so)
                        jf_o_js, jf_o_m = _pairs(fo)
                        js_p_js, js_p_m = _pairs(sp)
                        jf_p_js, jf_p_m = _pairs(fp)

                        js_o = 0.5 * (js_o_js[0] + js_o_js[1])
                        jf_o = 0.5 * (jf_o_js[0] + jf_o_js[1])
                        js_p = 0.5 * (js_p_js[0] + js_p_js[1])
                        jf_p = 0.5 * (jf_p_js[0] + jf_p_js[1])


                        strat = {}
                        for tag, sjs, sms, fjs, fms in (
                                ("o", js_o_js, js_o_m, jf_o_js, jf_o_m),
                                ("p", js_p_js, js_p_m, jf_p_js, jf_p_m)):
                            for lab, want in (("m", True), ("u", False)):
                                a = _strat_mean(sjs, sms, want)
                                b = _strat_mean(fjs, fms, want)
                                strat[f"j_same_{tag}_{lab}"] = a
                                strat[f"j_flip_{tag}_{lab}"] = b
                                strat[f"m_sem_{tag}_{lab}"] = a - b
                        jp = 0.25 * (jacc_pairs(mat, pos, rids, split, ("C", 0, "o"), ("C", 0, "p")) +
                                     jacc_pairs(mat, pos, rids, split, ("C", 1, "o"), ("C", 1, "p")) +
                                     jacc_pairs(mat, pos, rids, split, ("M", 0, "o"), ("M", 0, "p")) +
                                     jacc_pairs(mat, pos, rids, split, ("M", 1, "o"), ("M", 1, "p")))
                        rec.update({f"j_same_o{sfx}": js_o, f"j_flip_o{sfx}": jf_o,
                                    f"m_sem_o{sfx}": js_o - jf_o,
                                    f"j_same_p{sfx}": js_p, f"j_flip_p{sfx}": jf_p,
                                    f"m_sem_p{sfx}": js_p - jf_p,
                                    f"j_para{sfx}": jp})
                        rec.update({k + sfx: v for k, v in strat.items()})
                    out["rec"][split][ph] = rec


            rng = np.random.default_rng(C.SEED)
            out["nulls"] = {}
            for ph in C.PHEN_ORDER:
                rids = records.get(("test", ph))
                cand = out["candidates"].get(ph)
                if not rids or cand is None:
                    continue
                pool = cand["shared"] if cand["shared"].size else \
                    np.union1d(cand["top_C"], cand["top_M"])
                elig = cand["n_eligible"]
                n_perm = args.n_perm


                dnull = np.zeros(n_perm, dtype=np.float32)
                i0 = np.array([pos[("test", r, "C", 0, "o")] for r in rids])
                i1 = np.array([pos[("test", r, "C", 1, "o")] for r in rids])
                j0 = np.array([pos[("test", r, "M", 0, "o")] for r in rids])
                j1 = np.array([pos[("test", r, "M", 1, "o")] for r in rids])
                dC_all = np.abs(span[i1].astype(np.int8) - span[i0].astype(np.int8))
                dM_all = np.abs(span[j1].astype(np.int8) - span[j0].astype(np.int8))
                for b in range(n_perm):
                    pick = rng.choice(elig, size=pool.size, replace=False)
                    dnull[b] = 0.5 * (dC_all[:, pick].mean() + dM_all[:, pick].mean())


                mnull = np.zeros(n_perm, dtype=np.float32)
                ldC0 = last_j[np.array([pos[("test", r, "C", 0, "o")] for r in rids])]
                ldC1 = last_j[np.array([pos[("test", r, "C", 1, "o")] for r in rids])]
                ldM0 = last_j[j0]
                ldM1 = last_j[j1]
                for b in range(n_perm):
                    perm = rng.permutation(len(rids))
                    js = 0.5 * (rowwise_jaccard(ldC0, ldM0[perm]).mean() +
                                rowwise_jaccard(ldC1, ldM1[perm]).mean())
                    jf = 0.5 * (rowwise_jaccard(ldC0, ldM1[perm]).mean() +
                                rowwise_jaccard(ldC1, ldM0[perm]).mean())
                    mnull[b] = js - jf
                out["nulls"][ph] = {"delta_null": dnull, "msem_null": mnull,
                                    "n_perm": n_perm}
                print(f"[metrics] {model} L{L} {ph}: null Delta mean={dnull.mean():.4f} "
                      f"null M_sem mean={mnull.mean():.4f}", flush=True)

            dst = C.FEAT_DIR / args.out_subdir / model
            dst.mkdir(parents=True, exist_ok=True)
            with open(dst / f"layer_{L:02d}.pkl", "wb") as f:
                pickle.dump(out, f)
            print(f"[metrics] {model} L{L} -> {dst / f'layer_{L:02d}.pkl'}", flush=True)


if __name__ == "__main__":
    main()
