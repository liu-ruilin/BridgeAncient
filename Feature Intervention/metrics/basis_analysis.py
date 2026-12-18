from collections import defaultdict
from pathlib import Path
import json
import sys

import numpy as np
from transformers import AutoTokenizer

from shared.common import MODEL_ROOT, jsonl, sha
from data_preparation.form_controls import focal_grams, load_form_assignments
from metrics.intervention_metrics import PairedTest
from interventions.run_l14 import DATA, MODELS, frozen, read
from shared.anchors import token_at
from metrics.summarize_interventions import BOOTSTRAPS, PHENS, recovery

CONDS = {
    "S1-H": "K32_S1_H",
    "S0-H": "K32_S0_H",
    "S1-L": "K32_S1_L",
    "S0-L": "K32_S0_L",
}
CONTRASTS = {
    "EL": np.array([0, 0, 1, -1]),
    "EH": np.array([1, -1, 0, 0]),
    "HL": np.array([1, 0, -1, 0]),
    "I": np.array([1, -1, -1, 1]),
}
NAMES = ("Negation Scope", "Quantifier Scope", "Tense and Aspect",
         "Causality and Conditionality", "Contrast and Concession")
DIRECTIONS = {"C": "M → C", "M": "C → M"}

def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 0.0

def focal_tokens(model, items, records, variants):
    tok = AutoTokenizer.from_pretrained(str(MODEL_ROOT / model), local_files_only=True)
    assert tok.is_fast
    def prompt_of(it):
        var, rec = variants[it["vid"]], records[it["rid"]]
        a, c = (rec["focal_options"][str(i)] for i in (it["order"], 1 - it["order"]))
        content = f"文本：{var['text']}\n问题：{rec['focal_question']}\nA. {a}\nB. {c}\n请只回答 A 或 B。"
        if model.endswith("-Base"):
            return content + "\n答案："
        return tok.apply_chat_template([{"role":"user","content":content}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    result = {}
    lengths = []
    for offset in range(0, len(items), 256):
        chunk = items[offset:offset + 256]
        prompts = [prompt_of(it) for it in chunk]
        encoded = tok(prompts, add_special_tokens=False, return_offsets_mapping=True)
        for it, prompt, ids, offsets in zip(chunk, prompts, encoded["input_ids"], encoded["offset_mapping"]):
            var = variants[it["vid"]]
            begin = prompt.index("文本：") + len("文本：")
            text = var["text"]
            assert prompt[begin:begin + len(text)] == text
            spans = [(e["start"], e["end"]) for e in var["focal_evidence"]]
            assert all(0 <= a < z <= len(text) for a,z in spans)
            assert token_at(offsets, begin + max(z for a,z in spans) - 1) == it["focus_pos"]
            assert token_at(offsets, begin + len(text) - 1) == it["pos"]
            focal = tuple(t for t,(a,z) in zip(ids,offsets)
                          if a < z and any(a < begin + right and begin + left < z for left,right in spans))
            assert focal
            assert result.setdefault(it["vid"],focal) == focal
            lengths.append(len(ids))
    assert list(zip(lengths,(it["vid"] for it in items),(it["order"] for it in items))) == sorted(
        zip(lengths,(it["vid"] for it in items),(it["order"] for it in items)))
    assert set(result) == set(variants)
    return result

def overlap_table(records,variants,targets,model_runs):
    tokens = [focal_tokens(model,run.items,records,variants) for model,run in model_runs.items()]
    assert tokens[0] == tokens[1], "The model tokenizations differ at the focal spans"
    tokens = tokens[0]
    bigrams = {k:focal_grams(v) for k,v in variants.items()}
    unigrams = {k:{c for e in v["focal_evidence"] for c in e["text"] if c.isalnum()} for k,v in variants.items()}
    token_sets = {k:set(a) for k,a in tokens.items()}
    mapping = load_form_assignments(DATA, "test", variants)
    assert len(mapping) == 4*len(records)
    rows = {condition:[] for condition in CONDS}
    for rid,era,state,form in sorted(targets):
        receiver = targets[rid,era,state,form]
        row = mapping[rid,era,form]
        assert row["state_invariant_order_valid"]
        assert row["phenomenon"] == records[rid]["focal_factor"]
        donor_era = {"C":"M","M":"C"}[era]
        assert row["donor_era"] == donor_era
        for condition in CONDS:
            donor_state = 1 - state if condition.startswith("S1") else state
            donor_form = row["high_family"] if condition.endswith("H") else row["low_family"]
            donor = targets[rid,donor_era,donor_state,donor_form]
            assert variants[donor]["state"] == donor_state
            length = len(tokens[donor])
            scores = tuple(jaccard(f[receiver],f[donor]) for f in (bigrams,unigrams,token_sets))
            if condition.endswith("L"):
                high = targets[rid,donor_era,donor_state,row["high_family"]]
                high_score = jaccard(bigrams[receiver],bigrams[high])
                gap = row["focus_margins"][2*state + donor_state]
                assert high_score > scores[0] and np.isclose(high_score - scores[0],gap,atol=1e-14,rtol=0)
            rows[condition].append((*scores,length,len(tokens[receiver])-length))
    return {c:np.asarray(v) for c,v in rows.items()}

def cell_bootstrap(run,key,arrays,expected):
    rids,_,gap = run.units[key]
    clusters = np.asarray([run.clusters[rid] for rid in rids])
    pool = sorted(set(clusters))
    groups = [np.flatnonzero(clusters == k) for k in pool]
    rng = np.random.default_rng(42)
    indices = [np.concatenate([groups[k] for k in rng.integers(0,len(groups),len(groups))])
               for _ in range(BOOTSTRAPS)]
    matrix = np.column_stack((gap,*[v[:,0] for v in arrays.values()]))
    point = matrix.mean(axis=0)
    draws = np.stack([matrix[i].mean(axis=0) for i in indices])
    def estimate(delta,sampled):
        r,ci = recovery(delta,point[0],sampled,draws[:,0])
        assert r is not None and ci is not None
        return [r,*ci]
    for i,n in enumerate(CONDS.values(),1):
        matched = expected["rows"][":".join(key)][n]
        np.testing.assert_allclose(estimate(point[i],draws[:,i]),[matched["R"],*matched["R_CI95"]],
                                   atol=1e-12,rtol=0)
    result = {n:estimate(point[1:] @ c, draws[:,1:] @ c) for n,c in CONTRASTS.items()}
    for new,existing in (("EL","S1L_minus_S0L"),("HL","S1H_minus_S1L")):
        row=expected["paired_comparisons"][":".join(key)][existing]
        np.testing.assert_allclose(result[new],[row["R_difference"],*row["R_difference_CI95"]],atol=1e-12,rtol=0)
    return result

def decomposition(runs,summaries):
    report={}
    for model,run in runs.items():
        summary=summaries[model]
        scores = {n:run.margin(run.logs[n]) for n in CONDS.values()}
        assert all(np.isfinite(a).all() for a in scores.values())
        result={}
        for era in "CM":
            for ph in PHENS:
                key=era,ph
                raw = {n:run.values(values,key)[:, :2] for n,values in scores.items()}
                per_class=cell_bootstrap(run,key,raw,summary)
                gap = raw[CONDS["S1-L"]][:,1]
                assert all(np.array_equal(gap,x[:,1]) for x in raw.values())
                deltas=np.column_stack([v[:,0] for v in raw.values()])
                for n,c in CONTRASTS.items():
                    raw[n]=np.column_stack((deltas @ c,gap))
                result[key]=raw,per_class
        dirs={}
        for era,direction in DIRECTIONS.items():
            arrays = {key:v[0] for key,v in result.items()}
            macro = run.macro(era,arrays)
            old = summary["five_class_macro_by_recipient_era"][era]["results"]
            for n,reference in (*((n,n) for n in CONDS.values()),("EL","S1L_minus_S0L"),("HL","S1H_minus_S1L")):
                np.testing.assert_allclose([macro[n]["R"],*macro[n]["R_CI95"]],[old[reference]["R"],*old[reference]["R_CI95"]],
                                            atol=1e-12,rtol=0)
            dirs[direction]={key:result[era,ph][1] for key,ph in zip(NAMES,PHENS)}
            dirs[direction]["Macro Avg."]={n:[macro[n]["R"],*macro[n]["R_CI95"]] for n in CONTRASTS}
        report[model]=dirs
    return report

def main(stage):
    records = {r["record_id"]:r for r in jsonl(DATA/"test/records.jsonl")}
    variants = {v["variant_id"]:v for v in jsonl(DATA/"test/variants.jsonl")}
    assert len(records)==806 and len(variants)==6448
    targets = {}
    runs,summaries,manifest = {},{},{}
    for model in MODELS:
        formal,_,_,cfg=frozen(model)
        four={c["name"]:c for c in cfg["conditions"] if c["name"] in CONDS.values()}
        assert len(four)==4 and all(c["cross"] and c["mode"]=="selected" and c["k"]==32 for c in four.values())
        for label,n in CONDS.items():
            assert four[n]["sem"]==int(label[1]) and four[n]["form"]==label[-1]
        run=PairedTest(formal)
        for i in run.items:
            v=variants[i["vid"]]
            k=i["rid"],i["era"],i["state"],i["form"]
            assert (v["record_id"],v["side"],v["state"],v["form"])==k
            assert targets.setdefault(k,i["vid"])==i["vid"]
            rec=records[i["rid"]]
            assert i["cluster"]==rec["split_cluster_id"] and i["class"]==rec["focal_factor"]
        runs[model]=run
        summaries[model]=read(formal/"summary.json")
        manifest[model]={n:sha(formal/n) for n in ("completed.json","items.json","logits.npz","summary.json")}
    assert len(targets)==6448
    print("Formal Test input and output provenance verified",flush=True)
    distributions=overlap_table(records,variants,targets,runs)
    assert all(v.shape==(6448,5) and np.isfinite(v).all() for v in distributions.values())
    stats={cond:np.stack((v.mean(axis=0),*np.quantile(v,[.25,.75],axis=0)),axis=1).tolist()
           for cond,v in distributions.items()}
    print("C2 reconstructed all 6,448 pairs per condition",flush=True)
    effect=decomposition(runs,summaries)
    print("C3 reproduced archived four-cell and existing paired statistics",flush=True)
    (stage/"basis_metrics.json").write_text(json.dumps(
        {"C2":stats,"C3":effect,"bootstrap_repetitions":BOOTSTRAPS,"seed":42,"source_files":manifest},
        ensure_ascii=False,indent=2)+"\n")

if __name__=="__main__":
    main(Path(sys.argv[1]))
