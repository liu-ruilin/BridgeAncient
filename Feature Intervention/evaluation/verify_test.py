import argparse

import numpy as np

from shared.common import answer_index, WORK, dump, sha
from metrics.intervention_metrics import PairedTest
from interventions.run_l14 import DATA, MODELS, frozen, read

OUT=WORK/"outputs"
COND=("K32_S0_L","K32_S1_H","K32_S1_L","within_K32_S1_L","random0_S1_L","random1_S1_L","random2_S1_L","dense_S1_L","all_sae_S1_L")


def verify(model, layer, folder, conditions=COND):
    done=read(folder/"completed.json")
    pre=read(folder/"preflight.json")
    assert done["model"]==model and done["layer"]==layer and done["split"]=="test"
    assert done["dataset_variants_sha256"]==sha(DATA/"test/variants.jsonl")
    assert done["dataset_records_sha256"]==sha(DATA/"test/records.jsonl")
    assert done["parents"]==pre["parents"]==806 and done["readouts"]==pre["readouts"]==done["checks"]["next"]==12896
    assert tuple(c["name"] for c in done["conditions"])==conditions
    assert pre["passed"] and pre["form_failures_retained"]==0 and done["within_invalid_configs"]==0
    assert done["anchor"]=="focus_and_sentence_end" and done["cross_era_interventions_complete"]
    assert set(done["checks"]["checks"])==set(conditions) and not any(done["checks"]["checks"].values())
    discovery=OUT/f"discovery_l{layer}_dual_{model}"
    assert done["selection_sha256"]==sha(discovery/"selected_features.json")
    assert read(discovery/"completed.json")["checks"]["max_zero_delta_replay_error"]==0
    batch=PairedTest(folder)
    assert len(batch.items)==12896 and len(batch.clusters)==806
    assert set(batch.logs)==set(conditions)|{"clean"}
    assert all(x.shape==(12896,2) and np.isfinite(x).all() for x in batch.logs.values())
    assert (folder/"summary.json").is_file()
    print("FORMAL_TEST_VERIFIED",model,layer,806,12896,len(conditions),flush=True)
    return batch


def paired(model, other, layer=7, conditions=COND):
    formal,*_=frozen(model)
    reference=PairedTest(formal)
    key=lambda x:(x["rid"],x["vid"],x["order"],answer_index(x),x["cluster"])
    assert [key(x) for x in reference.items]==[key(x) for x in other.items]
    np.testing.assert_array_equal(other.logs["clean"],reference.logs["clean"])
    marg={l:{k:p.margin(p.logs[k]) for k in conditions} for l,p in ((layer,other),(14,reference))}
    results={}
    for a in reference.units:
        by_condition={k:[reference.values(marg[l][k],a)[:,:2] for l in (layer,14)] for k in conditions}
        result={f"{k}_L14_minus_L{layer}":np.column_stack((b[:,0]-a[:,0],b[:,1])) for k,(a,b) in by_condition.items()}
        for j,current_layer in enumerate((layer,14)):
            focal=by_condition["K32_S1_L"][j]
            rand=np.mean([by_condition[f"random{i}_S1_L"][j][:,0] for i in range(3)],axis=0)
            result[f"L{current_layer}_S1L_minus_random"]=np.column_stack((focal[:,0]-rand,focal[:,1]))
        results[a]=result
    return {e:reference.macro(e,results) for e in "CM"}


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--scope",choices=("xunzi","l7"),required=True)
    args=a.parse_args()
    if args.scope=="xunzi":
        model="Xunzi-Qwen3-8B"
        verify(model,14,OUT/f"intervention_extension_l14_test_{model}")
        return
    all_results={}
    for model in MODELS:
        batch=verify(model,7,OUT/f"intervention_l7_test_{model}")
        all_results[model]=paired(model,batch)
    dump(OUT/"layers/dual_dev_calibration/paired_l14_vs_l7_formal_test.json",all_results)
    print("PAIRED_LAYER_RESULTS_READY",flush=True)


if __name__=="__main__":
    main()
