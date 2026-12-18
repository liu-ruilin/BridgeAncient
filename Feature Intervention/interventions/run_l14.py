import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from shared.common import ROOT, MODEL_ROOT, WORK, dump, json, jsonl, seed, sha
from data_preparation.form_controls import assign
from interventions.intervene_selected_main import write_dual
from feature_analysis.localize_features import PHENS, pack
from sae_training.topk_ln import TopKSAE

DATA = ROOT / "data"
POST = WORK / "outputs/l14"
MODELS = ("Qwen3-8B", "Qwen3-8B-Base")
BUDGETS = (1, 4, 8, 128)


def read(file):
    return json.loads(file.read_text())


def frozen(model):
    formal = WORK / "outputs" / f"intervention_dual_test_{model}"
    discovery = WORK / "outputs" / f"discovery_dual_anchor_{model}"
    checkpoint = WORK / "sae" / f"{model}-tokenln-k128/layer_14.pt"
    config = read(formal / "completed.json")
    assert config["split"] == "test" and config["anchor"] == "focus_and_sentence_end"
    assert config["cross_era_interventions_complete"] and config["checks"]["next"] == config["readouts"] == 12896
    assert config["dataset_records_sha256"] == sha(DATA / "test/records.jsonl")
    assert config["dataset_variants_sha256"] == sha(DATA / "test/variants.jsonl")
    assert config["mapping_sha256"] == sha(DATA / "form_assignments.jsonl")
    assert config["selection_sha256"] == sha(discovery / "selected_features.json")
    assert config["sae_sha256"] == sha(checkpoint)
    return formal, discovery, checkpoint, config


def matching_budgets(discovery, selection):

    state = torch.load(discovery / "attribution_state.pt", map_location="cpu", weights_only=False)
    rng = np.random.default_rng(42)
    for i, key in enumerate(f"{era}:{ph}" for era in "CM" for ph in PHENS):
        budgets = selection[key]["budgets"]
        top = budgets["128"]["features"]
        frequency = state["fires"][i] / state["sites"][i]
        rms = np.sqrt(state["sq"][i] / state["sites"][i])
        active = np.flatnonzero(frequency > 0)
        stats = np.stack([np.log(np.maximum(frequency, 1e-12)), np.log(np.maximum(rms, 1e-12))], axis=1)
        stats = (stats - stats[active].mean(0)) / np.maximum(stats[active].std(0), 1e-8)
        for k in (1, 4):
            controls = []
            while len(controls)<3:
                used = set(top)
                subset = []
                for feature in top[:k]:
                    candidates = np.asarray([x for x in active if x not in used])
                    d = ((stats[candidates] - stats[feature]) ** 2).sum(axis=1)
                    nearest = candidates[np.argsort(d, kind="stable")[:32]]
                    chosen = int(rng.choice(nearest))
                    used.add(chosen)
                    subset.append(chosen)
                if subset not in controls:
                    controls.append(subset)
            budgets[str(k)] = {"features": top[:k], "random_sets": controls,
                "matching": "uniform among the 32 closest remaining active features in standardized log frequency and RMS; excludes top128"}
    return selection


def test_items(model, formal):
    records = {r["record_id"]: r for r in jsonl(DATA / "test/records.jsonl")}
    variants = {v["variant_id"]: v for v in jsonl(DATA / "test/variants.jsonl")}
    items = read(formal / "items.json")
    tok = AutoTokenizer.from_pretrained(str(MODEL_ROOT / model), local_files_only=True)
    tok.pad_token = tok.eos_token
    for row in items:
        v, r, order = variants[row["vid"]], records[row["rid"]], row["order"]
        content = (f"文本：{v['text']}\n问题：{r['focal_question']}\n"
                   f"A. {r['focal_options'][str(order)]}\nB. {r['focal_options'][str(1-order)]}\n请只回答 A 或 B。")
        prompt = (content + "\n答案：" if model.endswith("-Base") else
                  tok.apply_chat_template([{"role":"user","content":content}],tokenize=False,
                                          add_generation_prompt=True,enable_thinking=False))
        row["ids"] = tok(prompt,add_special_tokens=False)["input_ids"]
        assert int(row["state"]) == int(v["state"])
    assert len(records)==806 and len(items)==12896
    assert items == sorted(items,key=lambda x:(len(x["ids"]),x["vid"],x["order"]))
    return tok, items, variants


def conditions(suite):
    if suite == "ablation":
        return [("ablate_K32",32,None,None)] + [(f"ablate_random{i}",32,i,None) for i in range(3)]
    return [(f"K{k}_{name}",k,rep,donor) for k in BUDGETS for name,rep,donor in (
        ("S1_L", None, "cross_flip"), ("S0_L", None, "cross_same"), ("within_S1_L", None, "within_flip"),
        ("random0_S1_L",0,"cross_flip"), ("random1_S1_L",1,"cross_flip"), ("random2_S1_L",2,"cross_flip"))]


def donor_indices(items, variants):
    ix={(x["rid"],x["era"],x["state"],x["form"],x["order"]):i for i,x in enumerate(items)}
    mapping={(x["record_id"],x["receiver_era"],x["receiver_form"]):x for x in jsonl(DATA/"form_assignments.jsonl")
             if x["split"]=="test"}
    assert len(mapping)==806*4 and len(ix)==len(items)
    within={key:assign(variants,key[0],key[1],key[1],key[2])["low_family"] for key in mapping}
    result={key:[] for key in ("cross_flip","cross_same","within_flip")}
    for x in items:
        rid,era,state,form,order=(x[k] for k in ("rid","era","state","form","order"))
        other="M" if era=="C" else "C"
        low=mapping[rid,era,form]["low_family"]
        result["cross_flip"].append(ix[rid,other,1-state,low,order])
        result["cross_same"].append(ix[rid,other,state,low,order])
        result["within_flip"].append(ix[rid,era,1-state,within[rid,era,form],order])
    return {k:np.asarray(v) for k,v in result.items()}


def feature_indices(items, selection, k, rep):
    result=[]
    for item in items:
        donor_era="M" if item["era"]=="C" else "C"
        budget=selection[f"{donor_era}:{item['class']}"]["budgets"][str(k)]
        result.append(budget["features"] if rep is None else budget["random_sets"][rep])
    return np.asarray(result,dtype=np.int64)


def run(model, suite):
    formal, discovery, checkpoint, cfg = frozen(model)
    out = POST / suite / model
    out.mkdir(parents=True, exist_ok=True)
    if (out / "completed.json").exists():
        return
    selection=read(discovery/"selected_features.json")
    if suite=="budget":
        updated = matching_budgets(discovery, selection)
        frozen_path=out/"selected_budgets.json"
        if frozen_path.exists():
            assert read(frozen_path)==updated
        else:
            dump(frozen_path,updated)
    if suite=="budget":
        selection=updated
    tok,items,variants=test_items(model,formal)
    specs=conditions(suite)
    donors=donor_indices(items,variants) if suite=="budget" else {}
    config=dict(model=model,suite=suite,anchor=cfg["anchor"],batch=cfg["batch"],specs=[list(x) for x in specs],
        parent_test_sha256=sha(formal/"completed.json"),selection_sha256=cfg["selection_sha256"],
        source_sha256=sha(Path(__file__)),readouts=len(items))
    if (out/"config.json").exists():
        assert read(out/"config.json")==config
    else:
        dump(out/"config.json",config)
    batchsize=cfg["batch"]
    seed()
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model_obj=AutoModelForCausalLM.from_pretrained(str(MODEL_ROOT / model),local_files_only=True,
                                                torch_dtype=torch.float32,device_map="cuda",attn_implementation="sdpa").eval()
    model_obj.requires_grad_(False)
    model_obj.config.use_cache=False
    body=model_obj.model
    layers=body.layers
    originals=[layer.forward for layer in layers[:14]]
    layer=layers[13]
    ck=torch.load(checkpoint,map_location="cpu",weights_only=False)
    sae=TopKSAE(k=ck["config"]["k"]).cuda()
    sae.load_state_dict(ck["state"])
    sae.eval().requires_grad_(False)
    del ck
    head=model_obj.get_output_embeddings()
    labels=[tok.encode(a,add_special_tokens=False) for a in "AB"]
    assert labels==[[32],[33]]
    weights=head.weight[[32,33]]
    bias=head.bias[[32,33]] if getattr(head,"bias",None) is not None else None
    hidden=torch.from_numpy(np.load(formal/"anchor_hidden.npy"))
    clean=np.load(formal/"clean_logits.npy")
    assert hidden.shape==(len(items),2,4096) and clean.shape==(len(items),2)
    logpath=out/"logits.npz"
    progress=out/"progress.json"
    if progress.exists():
        status=read(progress)
        with np.load(logpath) as z:
            results={k:z[k] for k in z.files}
    else:
        status={"next":0,"max_anchor_replay_error":0.,"first_batch_cached_vs_direct":{}}
        results={name:np.full((len(items),2),np.nan,np.float32) for name,*_ in specs}
    groups={name:feature_indices(items,selection,k,rep) for name,k,rep,_ in specs}

    def project(ids,mask,bi):
        h=body(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
        return torch.nn.functional.linear(h[bi,mask.sum(1)-1],weights,bias)

    with torch.inference_mode():
        for st in range(status["next"],len(items),batchsize):
            rows=items[st:st+batchsize]
            end=st+len(rows)
            ids,mask,bi,pos=pack(rows,tok)
            focus=torch.tensor([x["focus_pos"] for x in rows],device="cuda")
            saved=[]
            handle=layer.register_forward_hook(lambda _m,_a,o:saved.append(o))
            body.layers=torch.nn.ModuleList(layers[:14])
            try:
                body(input_ids=ids,attention_mask=mask,use_cache=False)
            finally:
                body.layers=layers
                handle.remove()
            output,=saved
            h=output[0] if isinstance(output,tuple) else output
            receiver=hidden[st:end].cuda()
            coords=torch.stack((focus,pos),dim=1)
            observed=h[bi[:,None],coords]
            err=float((observed-receiver).abs().max())
            assert err<1e-4,(model,st,err)
            status["max_anchor_replay_error"]=max(status["max_anchor_replay_error"],err)
            zr=sae.encode(receiver)
            z_donor={kind:sae.encode(hidden[index[st:end]].cuda()) for kind,index in donors.items()}
            as_tuple=isinstance(output,tuple)

            def identity(x,*_args,**_kwargs):
                return (x,) if as_tuple else x

            def restore(*_args,**_kwargs):
                return output

            def forward_cached():
                try:
                    for block in layers[:13]:
                        block.forward=identity
                    layer.forward=restore
                    return project(ids,mask,bi)
                finally:
                    for block,fn in zip(layers[:14],originals):
                        block.forward=fn

            if st==0:
                reference=forward_cached().cpu().numpy()
                assert np.array_equal(reference,clean[st:end])
            for name,k,rep,kind in specs:
                jj=torch.as_tensor(groups[name][st:end],device="cuda")
                diff=-zr if kind is None else z_donor[kind]-zr
                delta=torch.einsum("bsk,bkd->bsd",diff.gather(2,jj[:,None,:].expand(-1,2,-1)),sae.decoder[jj])

                def patch(_module,_args,value):
                    hidden_state=value[0] if as_tuple else value
                    modified=write_dual(hidden_state,bi,focus,pos,delta)
                    return (modified,)+value[1:] if as_tuple else modified

                handle=layer.register_forward_hook(patch)
                try:
                    accelerated=forward_cached()
                    if st==0:
                        check=float((accelerated-project(ids,mask,bi)).abs().max())
                        assert check==0,(model,name,check)
                        status["first_batch_cached_vs_direct"][name]=check
                    results[name][st:end]=accelerated.cpu().numpy()
                finally:
                    handle.remove()
            status["next"]=end
            if (st//batchsize)%16==0 or end==len(items):
                tmp=out/"logits.tmp.npz"
                np.savez(tmp,**results)
                tmp.replace(logpath)
                dump(progress,status)
                print(suite,model,end,len(items),flush=True)
    assert set(results)=={x[0] for x in specs} and all(np.isfinite(x).all() for x in results.values())
    dump(out/"completed.json",{**config,"checks":status,"logits_sha256":sha(logpath)})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",choices=MODELS,required=True)
    parser.add_argument("--suite",choices=("ablation","budget"),required=True)
    args=parser.parse_args()
    run(args.model,args.suite)
