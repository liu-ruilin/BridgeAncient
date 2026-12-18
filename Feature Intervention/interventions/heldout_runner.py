from pathlib import Path
from collections import defaultdict
import argparse
import re

import numpy as np
import torch

from shared.common import answer_index, dataset_sha256, WORK, dump, jsonl, seed, sha
from data_preparation.form_controls import load_form_assignments
from interventions.intervene_selected_main import write_dual
from feature_analysis.localize_features import pack
from feature_analysis.localize_layer import inputs as discovery_items
from shared.models import answer_token_ids, load_model
from interventions.run_l14 import DATA, MODELS, frozen, read, test_items
from sae_training.topk_ln import TopKSAE

DEST=WORK/"outputs/l14/phenomenon_analysis"
NEG_PH="negation_scope"
QUANT_PH="quantification"
HELD_NEG={
    "C":re.compile(r"[非莫無无]"),
    "M":re.compile(r"并非|並非|没有|沒有"),
}
NEG={
    "C":re.compile(r"[不未非無无莫毋勿弗罔否]"),
    "M":re.compile(r"并非|並非|没有|沒有|没|沒|不|未|无|無|非"),
}
DOUBLE={
    "C":re.compile(r"[無无莫]不|未[嘗尝]不|未[有見见聞闻]不|無有不|无有不|無一不|无一不"),
    "M":re.compile(r"没有(?:一人|一个|任何人)?不|沒有(?:一人|一個|任何人)?不|无不|無不|无一不|無一不|未有不|莫不"),
}
EXISTENTIAL={"C":re.compile(r"有不|或不|有.*未"),"M":re.compile(r"有不|有.{0,8}不|某些.*不|一些.*不")}
DIRECT={"C":re.compile(r"皆|均|悉|咸|俱|盡|尽"),"M":re.compile(r"皆|均|都|全部|全数|一律")}
CONDITIONS=("S1_L","S0_L","random0","random1","random2")
BATCH=16
DIM=4096
WIDTH=16384

def peer(era):
    return "M" if era=="C" else "C"

def design():
    selected={"discovery":[],"test":[]}
    clusters={}
    for split,rows in selected.items():
        recs={rec["record_id"]:rec for rec in jsonl(DATA/split/"records.jsonl")}
        variants={v["variant_id"]:v for v in jsonl(DATA/split/"variants.jsonl")}
        mappings = load_form_assignments(DATA, split, variants) if split == "test" else {}
        clusters[split]={r["split_cluster_id"] for r in recs.values()}
        for rid,rec in sorted(recs.items()):
            ph=rec["focal_factor"]
            if ph==QUANT_PH and rec["subtype"]!="universal_vs_not_all":
                continue
            if ph not in (NEG_PH,QUANT_PH):
                continue
            texts={(e,f,s):variants[f"{rid}:{e}{s}{f}"] for e in "CM" for f in "AB" for s in (0,1)}
            focal={k:" ".join(span["text"] for span in v["focal_evidence"]) for k,v in texts.items()}
            if split=="discovery" and ph==NEG_PH and any(HELD_NEG[k[0]].search(v["text"]) for k,v in texts.items()):
                continue
            for e in "CM":
                for f in "AB":
                    if split=="discovery":
                        values=[focal[e,f,i] for i in (0,1)]
                        keep=(sum(bool(NEG[e].search(v)) for v in values)==1 if ph==NEG_PH
                              else (all(DIRECT[e].search(v) for v in values)
                                    and all(not DOUBLE[e].search(texts[e,f,i]["text"]) for i in (0,1))))
                    else:
                        mapping=mappings[rid,e,f]
                        assert mapping["state_invariant_order_valid"] and mapping["donor_era"]==peer(e)
                        donor=peer(e)
                        low=mapping["low_family"]
                        values=[focal[donor,low,s] for s in (0,1)]
                        if ph==NEG_PH:
                            keep=sum(bool(HELD_NEG[donor].search(v)) for v in values)==1
                        else:
                            matching=[i for i,v in enumerate(values) if DOUBLE[donor].search(v)]
                            keep=len(matching)==1 and bool(EXISTENTIAL[donor].search(values[1-matching[0]]))
                    if keep:
                        rows.append({"rid":rid,"era":e,"form":f,"class":ph,"cluster":rec["split_cluster_id"]})
    assert not clusters["discovery"] & clusters["test"]
    for split,rows in selected.items():
        assert {(r["era"],r["class"]) for r in rows}=={(e,ph) for e in "CM" for ph in (NEG_PH,QUANT_PH)}
        for e in "CM":
            for ph in (NEG_PH,QUANT_PH):
                keep=[r for r in rows if r["era"]==e and r["class"]==ph]
                print("DESIGN",split,e,ph,"forms",len(keep),"parents",len({r["rid"] for r in keep}),flush=True)
    return selected,mappings

def key(row):
    return row["rid"],row["era"],row["form"]

def index_items(rows):
    index={(key(row),row["state"],row["order"]):i for i,row in enumerate(rows)}
    assert len(index)==len(rows)
    return index

def features(stats):
    rng=np.random.default_rng(42)
    selection={}
    for (era,ph),v in stats.items():
        mean=v["attr"]/v["n"]
        active=np.flatnonzero(v["fires"]>0)
        rank=active[np.argsort(-np.abs(mean[active]),kind="stable")]
        assert len(rank)>160
        top=rank[:128]
        coords=np.stack((np.log(np.maximum(v["fires"]/v["sites"],1e-12)),
                         np.log(np.maximum(np.sqrt(v["sq"]/v["sites"]),1e-12))),axis=1)
        scale=coords[active].std(0).clip(1e-8)
        coords=(coords-coords[active].mean(0))/scale
        randoms=[]
        for _ in range(3):
            eligible=np.ones(WIDTH,dtype=bool)
            eligible[v["fires"]==0]=False
            eligible[top]=False
            control=[]
            for fid in top[:32]:
                pool=np.flatnonzero(eligible)
                distance=((coords[pool]-coords[fid])**2).sum(axis=1)
                near=pool[np.argsort(distance,kind="stable")[:32]]
                pick=int(rng.choice(near))
                eligible[pick]=False
                control.append(pick)
            randoms.append(control)
        selection[f"{era}:{ph}"]={"features":top[:32].tolist(),"random_sets":randoms,
                                "readouts":v["n"],"effective_sites":v["sites"]}
    return selection

class Runner:
    def __init__(self,model,checkpoint):
        seed()
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        self.llm=load_model(model,torch.float32)
        self.llm.requires_grad_(False)
        self.llm.config.use_cache=False
        self.layers=self.llm.model.layers
        self.target=self.layers[13]
        self.head=self.llm.get_output_embeddings()
        ck=torch.load(checkpoint,map_location="cpu",weights_only=True)
        assert ck["layer"]==14 and ck["config"]["k"]==128
        self.sae=TopKSAE(k=128).cuda().eval().requires_grad_(False)
        self.sae.load_state_dict(ck["state"])

    def logits(self,ids,mask,bi):
        h=self.llm.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
        labels=self.labels
        return torch.nn.functional.linear(h[bi,mask.sum(1)-1],self.head.weight[labels],
                                         self.head.bias[labels] if self.head.bias is not None else None)

    @staticmethod
    def anchors(batch,tok):
        ids,mask,bi,end=pack(batch,tok)
        focus=torch.tensor([x["focus_pos"] for x in batch],device="cuda",dtype=torch.long)
        return ids,mask,bi,focus,end

    @torch.no_grad()
    def latent_cache(self,tok,items,indices):
        latents=[]
        self.llm.model.layers=torch.nn.ModuleList(self.layers[:14])
        try:
            for start in range(0,len(indices),BATCH):
                batch=[items[i] for i in indices[start:start+BATCH]]
                ids,mask,bi,focus,end=self.anchors(batch,tok)
                pos=torch.stack((focus,end),1)
                captured=[]
                def hook(_m,_a,o):
                    h=o[0] if isinstance(o,tuple) else o
                    captured.append(self.sae.encode(h[bi[:,None],pos]).cpu())
                handle=self.target.register_forward_hook(hook)
                try:
                    self.llm.model(input_ids=ids,attention_mask=mask,use_cache=False)
                finally:
                    handle.remove()
                latents.append(captured[0])
        finally:
            self.llm.model.layers=self.layers
        return torch.cat(latents)

    def attribute(self,tok,items,retained,clean):
        self.labels=answer_token_ids(tok)
        idx=index_items(items)
        positions={key(r) for r in retained}
        rows=[i for i,row in enumerate(items) if key(row) in positions]
        into={item_i:local_i for local_i,item_i in enumerate(rows)}
        latents=self.latent_cache(tok,items,rows)
        stats={(e,ph):{"attr":np.zeros(WIDTH),"fires":np.zeros(WIDTH),"sq":np.zeros(WIDTH),"n":0,"sites":0}
               for e in "CM" for ph in (NEG_PH,QUANT_PH)}
        worst=0
        archived_worst=0
        for start in range(0,len(rows),BATCH):
            ixs=rows[start:start+BATCH]
            batch=[items[i] for i in ixs]
            ids,mask,bi,focus,end=self.anchors(batch,tok)
            opp=[idx[key(row),1-row["state"],row["order"]] for row in batch]
            zr=latents[start:start+len(ixs)].cuda()
            zd=latents[[into[i] for i in opp]].cuda()
            z=zr.detach().requires_grad_(True)
            sign=torch.tensor([1-2*answer_index(items[i]) for i in opp],device="cuda")
            def hook(_m,_a,o):
                h=(o[0] if isinstance(o,tuple) else o).detach()
                d=(z-zr)@self.sae.decoder
                patched=write_dual(h,bi,focus,end,d)
                return (patched,)+o[1:] if isinstance(o,tuple) else patched
            with torch.no_grad():
                direct_clean=self.logits(ids,mask,bi)
            handle=self.target.register_forward_hook(hook)
            try:
                lg=self.logits(ids,mask,bi)
                grads,=torch.autograd.grad(((lg[:,0]-lg[:,1])*sign).sum(),z)
            finally:
                handle.remove()
            error=float((lg.detach()-direct_clean).abs().max())
            assert error<1e-5,("Discovery zero-write replay",error)
            worst=max(worst,error)
            archive_error=float(np.max(np.abs(direct_clean.cpu().numpy()-clean[ixs])))
            assert archive_error<5e-3,("Discovery archive cross-check",archive_error)
            archived_worst=max(archived_worst,archive_error)
            assert not torch.count_nonzero(grads[focus==end,1])
            valid=torch.stack((torch.ones_like(focus,dtype=torch.bool),focus!=end),dim=1).unsqueeze(-1)
            attr=((zd-zr)*grads).sum(1).detach().cpu().numpy()
            fire=((zr>0)&valid).sum(1).cpu().numpy()
            sq=(zr.square()*valid).sum(1).cpu().numpy()
            assert np.isfinite(attr).all() and np.isfinite(sq).all()
            for i,row in enumerate(batch):
                v=stats[row["era"],row["class"]]
                v["attr"]+=attr[i]
                v["fires"]+=fire[i]
                v["sq"]+=sq[i]
                v["n"]+=1
                v["sites"]+=int(valid[i].sum().item())
            if start%256==0:
                print("DISCOVERY_ATTRIBUTION",start+len(batch),len(rows),flush=True)
        return features(stats),worst,archived_worst

    @torch.no_grad()
    def intervene(self,tok,items,retained,mapping,selection,clean):
        self.labels=answer_token_ids(tok)
        idx=index_items(items)
        positions={key(r) for r in retained}
        rows=[i for i,row in enumerate(items) if key(row) in positions]
        donors=[]
        for i in rows:
            row=items[i]
            rid,era,form=key(row)
            low=mapping[rid,era,form]["low_family"]
            dk=(rid,peer(era),low)
            donors.append((idx[dk,1-row["state"],row["order"]],idx[dk,row["state"],row["order"]]))
        needed=sorted(set(rows)|{d for pair in donors for d in pair})
        lookup={idx:i for i,idx in enumerate(needed)}
        latents=self.latent_cache(tok,items,needed)
        archive={name:[] for name in (*CONDITIONS,"clean")}
        replay=0
        altered_clean=0
        cache_error=0
        for start in range(0,len(rows),BATCH):
            ixs=rows[start:start+BATCH]
            batch=[items[i] for i in ixs]
            ids,mask,bi,focus,end=self.anchors(batch,tok)
            capture=[]
            h=self.target.register_forward_hook(lambda _m,_a,o:capture.append(o))
            try:
                obs=self.logits(ids,mask,bi)
            finally:
                h.remove()
            fresh=obs.cpu().numpy()
            error=float(np.max(np.abs(fresh-clean[ixs])))
            assert error<5e-3,("Formal clean cross-check",error)
            replay=max(replay,error)
            altered_clean+=int((fresh.argmax(axis=1)!=clean[ixs].argmax(axis=1)).sum())
            archive["clean"].append(fresh)
            recorded=capture[0]
            orig=recorded[0] if isinstance(recorded,tuple) else recorded
            zr=self.sae.encode(orig[bi[:,None],torch.stack((focus,end),1)])
            donor_z=[
                latents[[lookup[d[slot]] for d in donors[start:start+len(ixs)]]].cuda() for slot in (0,1)]
            configs=[selection[f"{peer(row['era'])}:{row['class']}"] for row in batch]
            for n in CONDITIONS:
                slot=int(n=="S0_L")
                if n.startswith("random"):
                    sets=[s["random_sets"][int(n[-1])] for s in configs]
                else:
                    sets=[s["features"] for s in configs]
                columns=torch.tensor(sets,device="cuda",dtype=torch.long)
                d=(donor_z[slot]-zr).gather(2,columns[:,None,:].expand(-1,2,-1))
                write=torch.einsum("bsk,bkd->bsd",d,self.sae.decoder[columns])
                def add(_m,_a,o):
                    x=o[0] if isinstance(o,tuple) else o
                    p=write_dual(x,bi,focus,end,write)
                    return (p,)+o[1:] if isinstance(o,tuple) else p
                hook=self.target.register_forward_hook(add)
                try:
                    original=[block.forward for block in self.layers[:14]]
                    try:
                        def skip(hidden_states,*args,**kwargs):
                            return (hidden_states,) if isinstance(recorded,tuple) else hidden_states
                        for block in self.layers[:13]:
                            block.forward=skip
                        self.target.forward=lambda *a,**kw:recorded
                        patched=self.logits(ids,mask,bi)
                    finally:
                        for block,fn in zip(self.layers[:14],original):
                            block.forward=fn
                    if start==0:
                        direct=self.logits(ids,mask,bi)
                        err=float((patched-direct).abs().max())
                        assert err<3e-4,("Test suffix replay",err)
                        cache_error=max(cache_error,err)
                finally:
                    hook.remove()
                archive[n].append(patched.cpu().numpy())
            if start%256==0:
                print("HELDOUT_TEST",start+len(batch),len(rows),flush=True)
        return rows,{n:np.concatenate(v) for n,v in archive.items()},replay,cache_error,altered_clean

def main(phase,model):
    source,match=design()
    if phase=="design":
        dump(DEST/"construction_design.json",{"selection":source,"dataset_sha256":dataset_sha256(DATA),
             "rules":{"negation_markers":{e:p.pattern for e,p in HELD_NEG.items()},
                      "quantifier_direct":{e:p.pattern for e,p in DIRECT.items()},
                      "quantifier_double":{e:p.pattern for e,p in DOUBLE.items()}}})
        return
    design_path=DEST/"construction_design.json"
    assert read(design_path)["selection"]==source
    assert read(design_path)["dataset_sha256"]==dataset_sha256(DATA)
    formal,_,checkpoint,cfg=frozen(model)
    out=DEST/model
    out.mkdir(parents=True,exist_ok=True)
    manifest={"model":model,"layer":14,"anchor":cfg["anchor"],
      "design_sha256":sha(design_path),"sae_sha256":cfg["sae_sha256"],"runner_sha256":sha(Path(__file__))}
    top_path=out/"heldout_selection.json"
    if top_path.exists():
        top=read(top_path)
        assert top["manifest"]==manifest
    else:
        tok,items,_,baseline,_,_=discovery_items(model)
        clean=np.load(baseline/"clean_logits.npy")
        runner=Runner(model,checkpoint)
        features,replay,archived_replay=runner.attribute(tok,items,source["discovery"],clean)
        top={"selection":features,"manifest":manifest,"max_discovery_replay_error":replay,
             "max_discovery_crosscheck_error":archived_replay}
        dump(top_path,top)
        print("DISCOVERY_FROZEN",out,flush=True)
    tok,items,_=test_items(model,formal)
    with np.load(formal/"logits.npz") as z:
        clean=z["clean"]
    if not top_path.exists():
        raise RuntimeError("Feature selection missing")
    if "runner" not in locals():
        runner=Runner(model,checkpoint)
    ids,archive,replay,cache_error,altered_clean=runner.intervene(tok,items,source["test"],match,top["selection"],clean)
    assert len(ids)==len(source["test"])*4
    tmp=out/".heldout_logits.npz"
    np.savez_compressed(tmp,rows=ids,**archive)
    tmp.replace(out/"heldout_logits.npz")
    dump(out/"completed.json",{"manifest":manifest,"selection_sha256":sha(top_path),
         "logits_sha256":sha(out/"heldout_logits.npz"),"readouts":len(ids),
         "formal_clean_crosscheck":replay,"clean_decision_discrepancies":altered_clean,"suffix_cache_replay":cache_error})
    print("C5_READY",out,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("design","run"))
    p.add_argument("--model",choices=MODELS)
    args=p.parse_args()
    main(args.phase,args.model)
