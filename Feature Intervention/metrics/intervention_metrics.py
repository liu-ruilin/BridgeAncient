import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from shared.common import answer_index, WORK, dump, json, jsonl, sha
from interventions.run_l14 import BUDGETS, DATA, MODELS, POST, frozen, read
from metrics.summarize_interventions import PHENS, direction_macro

CLASS=("C1 否定","C2 量化","C3 时体","C4 因果/条件","C5 转折/让步")
DIRECTION={"C":"今→古","M":"古→今"}
class PairedTest:
    def __init__(self, folder):
        self.items=read(folder/"items.json")
        items=self.items
        self.clusters={x["rid"]:x["cluster"] for x in items}
        ix={(x["rid"],x["era"],x["state"],x["form"],x["order"]):i for i,x in enumerate(items)}
        assert len(ix)==len(items)==12896
        opposite=np.array([ix[x["rid"],x["era"],1-x["state"],x["form"],x["order"]] for x in items])
        self.sign=np.array([1-2*answer_index(items[i]) for i in opposite])
        with np.load(folder/"logits.npz") as z:
            self.logs={name:z[name] for name in z.files}
        self.clean=self.margin(self.logs["clean"])
        gap=self.margin(self.logs["clean"][opposite])-self.clean
        self.units={}
        self.indices={}
        tmp=defaultdict(lambda:defaultdict(dict))
        self.rid_to_cells={}
        for i,x in enumerate(items):
            inner=tmp[x["era"],x["class"]][x["rid"]]
            inner[x["state"],x["form"],x["order"]]=i
        for key,parents in tmp.items():
            rids=sorted(parents)
            block=np.array([[[parents[rid][state,form,order] for order in (0,1)]
                            for state in (0,1) for form in "AB"] for rid in rids])
            newbase=self.clean[block].mean(2)
            den=gap[block].mean(axis=(1,2))
            self.indices[key]=block
            self.units[key]=(rids,newbase,den)

    def margin(self, arr):
        return (arr[:,0].astype(float)-arr[:,1].astype(float))*self.sign

    def values(self, margin, key, original_label=False):
        rids,baseline,den=self.units[key]
        prediction=margin[self.indices[key]].mean(2)
        factor=-1 if original_label else 1
        return np.column_stack(((prediction-baseline).mean(1),den,
                                (prediction*factor>0).mean(1),(baseline*factor>0).mean(1),(baseline<0).mean(1)))

    def macro(self, era, arrays, phenomena=PHENS):
        cells=[{
            "clusters":[self.clusters[rid] for rid in self.units[era,ph][0]],
            "arrays":arrays[era,ph]} for ph in phenomena]
        return direction_macro(cells)["results"]


def existing_analysis(formal, suite):
    p=PairedTest(formal)
    config=read(formal/"completed.json")
    base={}
    for key in p.units:
        arrays={c["name"]:p.values(p.margin(p.logs[c["name"]]),key,original_label=not c["sem"])
                for c in config["conditions"]}
        arrays["random_mean"]=np.mean([arrays[f"random{i}_S1_L"] for i in range(3)],axis=0)
        dense_delta=arrays["K32_S1_L"][:,0]-arrays["within_K32_S1_L"][:,0]
        arrays["cross_minus_within"]=np.column_stack((dense_delta,arrays["K32_S1_L"][:,1]))
        base[key]=arrays
    macros={}
    for era in "CM":
        macros[era]={"five":p.macro(era,base),"without_C5":p.macro(era,base,PHENS[:-1])}
    c=read(formal/"summary.json")
    for era in "CM":
        previous=c["five_class_macro_by_recipient_era"][era]["results"]
        for name,row in previous.items():
            if name not in macros[era]["five"]:
                continue
            expected=macros[era]["five"][name]
            assert row["R"] is not None and np.isclose(row["R"],expected["R"],atol=1e-12),name
            assert np.isclose(row["donor_accuracy"],expected["donor_accuracy"],atol=1e-12),name

    follow=POST/suite/config["model"] if suite else None
    if follow and (follow/"completed.json").exists():
        done=read(follow/"completed.json")
        assert done["parent_test_sha256"]==sha(formal/"completed.json")
        assert done["logits_sha256"]==sha(follow/"logits.npz")
        assert done["checks"]["next"]==12896
        assert all(v==0 for v in done["checks"]["first_batch_cached_vs_direct"].values())
        extras={}
        with np.load(follow/"logits.npz") as z:
            assert all(z[k].shape==(12896,2) and np.isfinite(z[k]).all() for k in z.files)
            margins={k:p.margin(z[k]) for k in z.files}
        for key in p.units:
            x={name:p.values(arr,key,original_label=(suite=="ablation" or "S0_L" in name))
               for name,arr in margins.items()}
            if suite=="ablation":
                x["ablate_random_mean"]=np.mean([x[f"ablate_random{i}"] for i in range(3)],axis=0)
                extra=x["ablate_K32"][:,2]-x["ablate_random_mean"][:,2]

                x["ablate_minus_random"]=np.column_stack((x["ablate_K32"][:,0]-x["ablate_random_mean"][:,0],
                       x["ablate_K32"][:,1],extra,np.zeros_like(extra),x["ablate_K32"][:,4]))
            else:
                for k in BUDGETS:
                    x[f"K{k}_random_mean"]=np.mean([x[f"K{k}_random{i}_S1_L"] for i in range(3)],axis=0)
            extras[key]=x
        for era in "CM":
            macros[era][suite]=p.macro(era,extras)
    return c,macros


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--suite",choices=("ablation","budget","initial"),default="initial")
    args=ap.parse_args()
    out=POST/"tables"
    out.mkdir(parents=True,exist_ok=True)
    source={}
    overview={}
    for model in MODELS:
        formal,*_=frozen(model)
        summary,analysis=existing_analysis(formal,None if args.suite=="initial" else args.suite)
        if args.suite=="budget":
            prior=out/"ablation_paired_metrics.json"
            if prior.exists():
                completed_ablation=read(prior)[model]
                for era in "CM":
                    if "ablation" in completed_ablation[era]:
                        analysis[era]["ablation"]=completed_ablation[era]["ablation"]
        source[model]=summary
        overview[model]=analysis
    for model in MODELS:
        for era in DIRECTION:
            group = overview[model][era]
            main_metrics = group["five"]
            group["all_sae_to_dense_recovery"] = main_metrics["all_sae_S1_L"]["R"] / main_metrics["dense_S1_L"]["R"]
    dump(out / f"{args.suite}_paired_metrics.json", overview)
    dump(out / "formal_test_per_class.json", {model: result["rows"] for model, result in source.items()})


def matched_random_macro(folder):
    test = PairedTest(folder)
    margins = [test.margin(test.logs[f"random{i}_S1_L"]) for i in range(3)]
    inputs = {key: {"random_mean": np.mean([test.values(margin, key) for margin in margins], axis=0)}
              for key in test.units}
    return {era: test.macro(era, inputs)["random_mean"] for era in DIRECTION}


if __name__=="__main__":
    main()
