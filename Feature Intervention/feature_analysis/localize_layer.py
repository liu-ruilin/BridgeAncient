import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from shared.common import answer_index, dataset_sha256, ROOT, MODEL_ROOT, WORK, dump, jsonl, seed, sha
from feature_analysis.localize_features import PHENS, pack
from shared.anchors import token_at
from sae_training.topk_ln import TopKSAE
from shared.models import answer_token_ids, load_model
from shared.models import EXTENSION_LAYERS
from evaluation.preflight_extensions import EXTENSIONS, input_rows

DATA = ROOT / "data"
N = 12896
D = 4096
WIDTH = 16384
BATCH = 16
ANCHOR = "focus_and_sentence_end"


def inputs(model):
    baseline = WORK / "outputs" / f"discovery_single_anchor_{model}"
    prior = json.loads((baseline / "completed.json").read_text())
    for kind in ("records", "variants"):
        rel = f"discovery/{kind}.jsonl"
        assert prior[f"dataset_{kind}_sha256"] == sha(DATA / rel)
    assert prior["model"] == model and prior["layer"] == 14 and prior["batch"] == BATCH
    items = json.loads((baseline / "items.json").read_text())
    assert len(items) == prior["readouts"] == N
    old_index = {(row["vid"], row["order"]): row for row in items}
    records = {row["record_id"]: row for row in jsonl(DATA / "discovery/records.jsonl")}
    variants = list(jsonl(DATA / "discovery/variants.jsonl"))
    assert len(records) == 806 and len(variants) == 6448 and len(old_index) == N
    tok = AutoTokenizer.from_pretrained(str(MODEL_ROOT / model), local_files_only=True)
    tok.pad_token = tok.eos_token
    for variant in variants:
        text = variant["text"]
        evidence = variant["focal_evidence"]
        assert all(0 <= s["start"] < s["end"] <= len(text)
                   and text[s["start"]:s["end"]] == s["text"] for s in evidence)
        right = max(s["end"] for s in evidence)
        record = records[variant["record_id"]]
        opts = record["focal_options"]
        for order in (0, 1):
            row = old_index[variant["variant_id"], order]
            assert (row["rid"], row["class"], row["era"], row["state"], row["form"]) == (
                record["record_id"], record["focal_factor"], variant["side"], int(variant["state"]),
                variant["form"])
            content = (f"文本：{text}\n问题：{record['focal_question']}\n"
                       f"A. {opts[str(order)]}\nB. {opts[str(1-order)]}\n请只回答 A 或 B。")
            prompt = (content + "\n答案：" if model.endswith("-Base") else
                      tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False))
            enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
            offsets = enc["offset_mapping"]
            begin = prompt.index(content) + len("文本：")
            focus = token_at(offsets, begin + right - 1)
            end = token_at(offsets, begin + len(text) - 1)
            assert row["ids"] == enc["input_ids"] and row["pos"] == end
            assert focus <= end and offsets[end][1] <= begin + len(text) + 1
            row["focus_pos"] = focus
            row["distinct_sites"] = focus != end
    ix = {(x["rid"], x["era"], x["state"], x["form"], x["order"]): i for i, x in enumerate(items)}
    assert len(ix) == N
    donors = np.array([ix[x["rid"], x["era"], 1-x["state"], x["form"], x["order"]] for x in items])
    for x in items:
        y = items[ix[x["rid"], x["era"], x["state"], x["form"], 1-x["order"]]]
        assert x["pos"] == y["pos"] and x["focus_pos"] == y["focus_pos"]
        assert x["ids"][:x["pos"]+1] == y["ids"][:y["pos"]+1]
    assert np.array_equal(donors[donors], np.arange(N))
    distinct = np.array([x["distinct_sites"] for x in items])
    check = {"coincident_receiver_sites": int((~distinct).sum()),
             "distinct_receivers_with_coincident_donor_sites": int((distinct & ~distinct[donors]).sum())}
    return tok, items, donors, baseline, prior, check


def choose(state):
    selection = {}
    rng = np.random.default_rng(42)
    for i, key in enumerate(f"{era}:{ph}" for era in "CM" for ph in PHENS):
        n, sites = int(state["n"][i]), int(state["sites"][i])
        assert n > 0 and n <= sites <= 2*n
        mean = state["sum"][i] / n
        freq = state["fires"][i] / sites
        rms = np.sqrt(state["sq"][i] / sites)
        active = np.flatnonzero(freq > 0)
        rank = active[np.argsort(-np.abs(mean[active]), kind="stable")]
        assert len(rank) >= 256
        top = rank[:128]
        stats = np.stack([np.log(np.maximum(freq, 1e-12)), np.log(np.maximum(rms, 1e-12))], axis=1)
        features = (stats - stats[active].mean(0)) / np.maximum(stats[active].std(0), 1e-8)
        budgets = {}
        for n_features in (8, 32, 128):
            chosen = top[:n_features]
            randoms = []
            for _ in range(3):
                used = set(map(int, top))
                ids = []
                for j in chosen:
                    pool = np.array([candidate for candidate in active if int(candidate) not in used])
                    distance = ((features[pool]-features[j])**2).sum(axis=1)
                    nearest = pool[np.argsort(distance, kind="stable")[:32]]
                    feature = int(rng.choice(nearest))
                    ids.append(feature)
                    used.add(feature)
                assert ids not in randoms
                randoms.append(ids)
            budgets[str(n_features)] = dict(features=chosen.tolist(), signed_mean_attribution=mean[chosen].tolist(),
                random_sets=randoms, matching="uniform among 32 nearest remaining active features in standardized log-frequency/log-RMS; excludes top128",
                selected_frequency=freq[chosen].tolist(), selected_RMS=rms[chosen].tolist(),
                random_frequency=[freq[ids].tolist() for ids in randoms], random_RMS=[rms[ids].tolist() for ids in randoms])
        selection[key] = dict(readouts=n, effective_sites=sites, active_features=len(active), budgets=budgets)
    return selection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("Qwen3-8B","Qwen3-8B-Base",*EXTENSIONS), required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--layer", type=int, required=True, choices=(7, 13, 14, 16, 19, 27))
    parser.add_argument("--sae-tag", required=True)
    args = parser.parse_args()
    layer = args.layer
    extension = args.model in EXTENSIONS
    if extension:
        assert layer in EXTENSION_LAYERS[args.model]
        tok, items, donors = input_rows(args.model, "discovery")
        assert len(items) == N
        distinct = np.array([x["distinct_sites"] for x in items])
        input_checks = {"coincident_receiver_sites": int((~distinct).sum()),
                        "distinct_receivers_with_coincident_donor_sites": int((distinct & ~distinct[donors]).sum())}
        baseline, prior = None, None
    else:
        assert layer in (7, 27)
        tok, items, donors, baseline, prior, input_checks = inputs(args.model)
    out = WORK / "outputs" / f"discovery_l{layer}_dual_{args.model}"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = WORK / "sae" / (args.model+args.sae_tag) / f"layer_{layer:02d}.pt"
    ck_sha = sha(checkpoint)
    trained = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = trained["config"]
    assert trained["layer"] == layer and cfg["model"] == args.model and cfg["k"] == 128
    del trained
    config = {"model":args.model, "anchor":ANCHOR, "parents":806,"readouts":N,"seed":42,"layer":layer,"batch":BATCH,
              "dataset_sha256":dataset_sha256(DATA), "source_code_sha256":sha(Path(__file__)),
              "dataset_records_sha256":sha(DATA/"discovery/records.jsonl"), "dataset_variants_sha256":sha(DATA/"discovery/variants.jsonl"),
              "scope":"frozen_discovery_selection", "precision":"FP32 TF32 off","sae_sha256":ck_sha,
              "selection":"sum signed site contributions per readout, then rank absolute mean by source era and class",
              "random_matching":"frequency and RMS across effective sites; one feature set is shared by both sites",
              "collision_rule":"if receiver sites coincide, apply the donor focus direction once",
              "baseline_discovery":str(baseline) if baseline else None,
              "baseline_clean_sha256":sha(baseline/"clean_logits.npy") if baseline else None,
              "input_checks":input_checks}
    if (out/"config.json").exists():
        assert json.loads((out/"config.json").read_text()) == config
    else:
        dump(out/"config.json",config)
        dump(out/"items.json",items)
    print("DUAL_DISCOVERY_INPUTS_OK",json.dumps(input_checks),flush=True)
    if args.prepare_only or (out/"completed.json").exists():
        return
    seed()
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    llm=load_model(args.model, torch.float32)
    llm.requires_grad_(False)
    llm.config.use_cache=False
    layers=llm.model.layers
    target=layers[layer - 1]
    head=llm.get_output_embeddings()
    labelids=answer_token_ids(tok)
    weight=head.weight[labelids]
    bias=head.bias[labelids] if getattr(head,"bias",None) is not None else None

    def logits(ids, mask, bi):
        h = llm.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        return torch.nn.functional.linear(h[bi, mask.sum(1)-1], weight, bias)

    clean_path=(baseline if baseline else out)/"clean_logits.npy"
    if not clean_path.exists():
        clean_ref = np.empty((N, 2), np.float32)
        with torch.no_grad():
            for start in range(0, N, BATCH):
                batch = items[start:start+BATCH]
                ids, mask, bi, _ = pack(batch, tok)
                clean_ref[start:start+len(batch)] = logits(ids, mask, bi).cpu().numpy()
                if start % (64*BATCH) == 0:
                    print("CLEAN_LOGITS", start+len(batch), N, flush=True)
        temp = out/".clean_logits.tmp.npy"
        np.save(temp, clean_ref)
        temp.replace(clean_path)
    clean=np.load(clean_path)
    assert clean.shape == (N, 2) and np.isfinite(clean).all()
    hidden_file = out / "dual_anchor_hidden.npy"
    if not hidden_file.exists():
        hidden = np.empty((N, 2, D), np.float32)
        llm.model.layers = torch.nn.ModuleList(layers[:layer])
        try:
            with torch.no_grad():
                for st in range(0, N, BATCH):
                    batch = items[st:st+BATCH]
                    ids,mask,bi,end = pack(batch, tok)
                    focus = torch.tensor([x["focus_pos"] for x in batch], device="cuda")
                    positions = torch.stack((focus, end), dim=1)
                    def capture(_model, _args, output):
                        residual = output[0] if isinstance(output, tuple) else output
                        hidden[st:st+len(batch)] = residual[bi[:, None], positions].cpu().numpy()
                    hook = target.register_forward_hook(capture)
                    try:
                        llm.model(input_ids=ids, attention_mask=mask, use_cache=False)
                    finally:
                        hook.remove()
                    if st % (BATCH*64) == 0:
                        print("DUAL_ANCHORS", st+len(batch), N, flush=True)
        finally:
            llm.model.layers = layers
        temp = out / ".dual_anchor_hidden.tmp.npy"
        np.save(temp, hidden)
        temp.replace(hidden_file)
    hidden = np.load(hidden_file)
    assert hidden.shape == (N, 2, D) and np.isfinite(hidden).all()
    hidden = torch.from_numpy(hidden)
    print("DUAL_ANCHORS_READY",flush=True)

    ck=torch.load(checkpoint,map_location="cpu",weights_only=False)
    sae=TopKSAE(k=ck["config"]["k"]).cuda()
    sae.load_state_dict(ck["state"])
    sae.eval().requires_grad_(False)
    keys={(era,ph):i for i,(era,ph) in enumerate((e,p) for e in "CM" for p in PHENS)}
    state_file=out/"attribution_state.pt"
    if state_file.exists():
        state=torch.load(state_file,map_location="cpu",weights_only=False)
    else:
        state={"next":0,"sum":np.zeros((10,WIDTH),np.float64),"fires":np.zeros((10,WIDTH),np.float64),
               "sq":np.zeros((10,WIDTH),np.float64),"n":np.zeros(10,np.int64),"sites":np.zeros(10,np.int64),"checks":{}}

    for st in range(state["next"],N,BATCH):
        batch=items[st:st+BATCH]
        bs=len(batch)
        ids,mask,bi,end=pack(batch,tok)
        focus_pos=torch.tensor([x["focus_pos"] for x in batch],device="cuda")
        distinct=focus_pos!=end
        with torch.no_grad():
            zr=sae.encode(hidden[st:st+bs].cuda())
            zd=sae.encode(hidden[donors[st:st+bs]].cuda())
        z=zr.detach().requires_grad_(True)

        def hook_for(delta):
            def patch(_m,_a,output):
                orig=output[0] if isinstance(output,tuple) else output
                if st == 0 and not state["checks"].get("prefix_replay_checked"):
                    cached = hidden[st:st+bs].cuda()
                    observed = orig[bi[:, None], torch.stack((focus_pos, end), dim=1)]
                    torch.testing.assert_close(observed, cached, rtol=1e-5, atol=1e-4)
                    state["checks"]["prefix_replay_checked"] = True
                h=orig.detach().clone()
                write=delta() @ sae.decoder
                h[bi,focus_pos]=h[bi,focus_pos]+write[:,0]
                h[bi[distinct],end[distinct]]=h[bi[distinct],end[distinct]]+write[distinct,1]
                return (h,)+output[1:] if isinstance(output,tuple) else h
            return patch

        signs=torch.tensor([1-2*answer_index(items[j]) for j in donors[st:st+bs]],device="cuda")
        h=target.register_forward_hook(hook_for(lambda: z-zr))
        try:
            lg=logits(ids,mask,bi)
            obj=((lg[:,0]-lg[:,1])*signs).sum()
            grad,=torch.autograd.grad(obj,z)
        finally:
            h.remove()
        replay=float(np.max(np.abs(lg.detach().cpu().numpy()-clean[st:st+bs])))
        assert replay<1e-4,("zero-delta replay mismatch",replay,st)
        state["checks"]["max_zero_delta_replay_error"]=max(replay,state["checks"].get("max_zero_delta_replay_error",0.))
        if st==0 and "finite_difference" not in state["checks"]:
            flat=int(grad[0].abs().argmax().item())
            site,feature=divmod(flat,WIDTH)
            eps=.1
            measured=[]
            for sign in (-1.,1.):
                perturb=torch.zeros_like(zr)
                perturb[0,site,feature]=sign*eps
                handle=target.register_forward_hook(hook_for(lambda:perturb))
                try:
                    with torch.no_grad():
                        observed=logits(ids,mask,bi)
                        measured.append(float((observed[0,0]-observed[0,1])*signs[0]))
                finally:
                    handle.remove()
            numerical=(measured[1]-measured[0])/(2*eps)
            analytic=float(grad[0,site,feature])
            error=abs(numerical-analytic)
            assert error<max(.001,.05*abs(analytic)),(site,feature,numerical,analytic,error)
            state["checks"]["finite_difference"]=dict(site=site,feature=feature,epsilon=eps,
                                                      numerical=numerical,analytic=analytic,abs_error=error)
            print("DUAL_GRADIENT_CHECK",state["checks"]["finite_difference"],flush=True)
        assert not torch.count_nonzero(grad[~distinct,1]).item()
        valid=torch.stack((torch.ones_like(distinct),distinct),dim=1).unsqueeze(-1)
        attr=((zd-zr)*grad).sum(dim=1).detach().cpu().numpy()
        fires=((zr>0)&valid).sum(dim=1).cpu().numpy()
        sq=(zr.square()*valid).sum(dim=1).cpu().numpy()
        assert np.isfinite(attr).all() and np.isfinite(sq).all()
        for i,row in enumerate(batch):
            k=keys[row["era"],row["class"]]
            state["sum"][k]+=attr[i]
            state["fires"][k]+=fires[i]
            state["sq"][k]+=sq[i]
            state["n"][k]+=1
            state["sites"][k]+=1+row["distinct_sites"]
        state["next"]=st+bs
        if st%(BATCH*32)==0 or state["next"]==N:
            temp=state_file.with_suffix(".tmp")
            torch.save(state,temp)
            temp.replace(state_file)
            print("DUAL_ATTRIBUTION",state["next"],N,flush=True)
        del grad,z,zr,zd,lg,obj
    assert state["n"].sum()==N
    assert state["sites"].sum()==2*N-input_checks["coincident_receiver_sites"]
    selection=choose(state)
    dump(out/"selected_features.json",selection)
    dump(out/"completed.json",{**config,"checks":state["checks"],"feature_selection_complete":True,
                               "clean_logits_sha256":sha(clean_path),
                               "selected_features_sha256":sha(out/"selected_features.json"),"formal_test_started":False})
    print("DUAL_DISCOVERY_COMPLETE",args.model,flush=True)


if __name__=="__main__":
    main()
