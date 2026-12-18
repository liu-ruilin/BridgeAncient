from collections import defaultdict
import argparse
import numpy as np

from shared.common import dataset_sha256, WORK, dump, jsonl, sha
from data_preparation.form_controls import load_form_assignments
from metrics.intervention_metrics import PairedTest
from interventions.run_l14 import DATA, MODELS, frozen, read
from metrics.summarize_interventions import PHENS, BOOTSTRAPS, recovery
from metrics.basis_analysis import focal_tokens, jaccard

OUT=WORK/"outputs/l14/phenomenon_analysis"
DIR={"C":"M → C","M":"C → M"}
NAMES=("Negation Scope","Quantifier Scope","Tense and Aspect","Causality and Conditionality","Contrast and Concession")
SPLIT_LABELS=("Causality (Cond. vs. Cause)","Causality (Explicit vs. Listing)")
CT=("S1-L","S0-L","S1-H","S0-H")


def pair_axes(p):
    index={(x["rid"],x["era"],x["state"],x["form"],x["order"]):i for i,x in enumerate(p.items)}
    opposite=[index[x["rid"],x["era"],1-x["state"],x["form"],x["order"]] for x in p.items]
    gap=p.margin(p.logs["clean"][opposite])-p.clean
    return gap, index

def archive_inputs(model):
    formal,*_=frozen(model)
    return PairedTest(formal),read(formal/"summary.json")

def phenomenon_metrics(data,records):
    report={}
    for model,(p,s) in data.items():
        report[model]={}
        for era,direction in DIR.items():
            results={}
            for ph,label in zip(PHENS,NAMES):
                k=era,ph
                rid,_,gap=p.units[k]
                ids=p.indices[k]
                raw={n:p.values(p.margin(p.logs[n]),k)[:,0] for n in ("K32_S1_L","K32_S0_L")}
                for n,v in raw.items():
                    np.testing.assert_allclose(v.mean(),s["rows"][f"{era}:{ph}"][n]["delta_LD"],atol=1e-12,rtol=0)
                old=s["paired_comparisons"][f"{era}:{ph}"]["S1L_minus_S0L"]["R_difference"]
                np.testing.assert_allclose((raw["K32_S1_L"]-raw["K32_S0_L"]).mean()/gap.mean(),old,atol=1e-12,rtol=0)
                patched=p.margin(p.logs["K32_S1_L"])[ids]
                clean=p.clean[ids]
                if ph=="causal_conditional":
                    tags=("condition_vs_asserted_cause","causal_assertion_vs_listing")
                    subsets=[(label,np.array([records[r]["subtype"]==tag for r in rid]))
                             for label,tag in zip(SPLIT_LABELS,tags)]
                    assert tuple(m.sum() for _,m in subsets)==(61,72)
                else:
                    subsets=[(label,np.ones(len(rid),bool))]
                for name,mask in subsets:
                    c,d=clean[mask],patched[mask]
                    clean_mean=c.mean(axis=2)
                    patched_mean=d.mean(axis=2)
                    clean_ok=clean_mean<0
                    clean_wrong=clean_mean>0
                    flips=(patched_mean>0)&clean_ok
                    restores=(patched_mean<0)&clean_wrong
                    n_wrong=int(clean_wrong.sum())
                    n_restored=int(restores.sum())
                    both=((c<0)&(d>0)).all(axis=2)
                    assert np.all(both<=flips)
                    a,b=(raw[n][mask].mean() for n in ("K32_S1_L","K32_S0_L"))
                    den=gap[mask].mean()
                    v=dict(n=int(mask.sum()),den=den,s1=a,s0=b,clean=float(clean_ok.mean()),
                           el=(a-b)/den,clean_flip=float(flips.sum()/clean_ok.sum()),both_flip=float(both.mean()),
                           clean_correct_n=int(clean_ok.sum()),clean_flip_n=int(flips.sum()),both_flip_n=int(both.sum()),
                           clean_wrong_n=n_wrong,clean_wrong_orig_n=n_restored,
                           clean_tie_n=int((clean_mean==0).sum()),
                           clean_wrong_orig=n_restored/n_wrong if n_wrong else None)
                    results[name]=v
            report[model][direction]=results
    return report

def overlap_rows(data,records,variants):
    tokens=[focal_tokens(m,p.items,records,variants) for m,(p,_) in data.items()]
    assert tokens[0]==tokens[1]
    sets={v:set(ids) for v,ids in tokens[0].items()}
    mapping = load_form_assignments(DATA, "test", variants)
    base=next(iter(data.values()))[0]
    rows={}
    for item in base.items:
        if item["order"]!=0:
            continue
        rid,era,state,form=(item[k] for k in ("rid","era","state","form"))
        m=mapping[rid,era,form]
        assert m["state_invariant_order_valid"]
        r=sets[item["vid"]]
        rows[rid,era,state,form]=[
            jaccard(r, sets[f"{rid}:{m['donor_era']}{(1-state) if c[1]=='1' else state}{m['high_family' if c[-1]=='H' else 'low_family']}"])
            for c in CT
        ]
    assert len(rows)==6448
    return rows

def obs_by_class(p,era,overlaps):
    gap,_=pair_axes(p)
    values=[]
    for ph in PHENS:
        k=era,ph
        pids=p.indices[k].reshape(-1,2)
        var=[p.items[i] for i in pids[:,0]]
        sites=[(v["rid"],v["era"],v["state"],v["form"]) for v in var]
        j=np.asarray([overlaps[a] for a in sites])
        d=np.column_stack([(p.margin(p.logs[f"K32_{n.replace('-','_')}"])[pids]-p.clean[pids]).mean(1) for n in CT])
        clusters=[v["cluster"] for v in var]
        values.append((j,d,gap[pids].mean(1),clusters))
    return values

def interval(draws):
    valid=draws[np.isfinite(draws)]
    return np.quantile(valid,[.025,.975]).tolist() if valid.size else None

def broad_result(cells,method):
    matched=method=="matched"
    masks=[]
    for j,_,_,_ in cells:
        if matched:
            masks.append(np.logical_or.reduce([np.isin(j[:,i],np.intersect1d(j[:,i],j[:,i^1])) for i in range(4)]))
        elif method=="low":
            masks.append((j[:,:2]<.10).all(axis=1))
        else:
            masks.append((j[:,:2]==0).all(axis=1))
    cs=sorted({c for row,mask in zip(cells,masks) for c,keep in zip(row[3],mask) if keep})
    assert cs
    index={c:i for i,c in enumerate(cs)}
    rng=np.random.default_rng(42)
    W=np.vstack([np.ones(len(cs)),rng.multinomial(len(cs),np.full(len(cs),1/len(cs)),size=BOOTSTRAPS)])
    r_bands=[]
    denom_bands=[]
    counts=np.zeros(2)
    j_sum=np.zeros(2)
    sample_clusters=[]
    for (j,d,g,clusters),eligible in zip(cells,masks):
        local=np.array([index.get(c,-1) for c in clusters])
        sample_clusters.append(len(set(local[eligible])))
        if matched:
            rr=[]
            gg=[]
            for tier in (0,1):
                i,k=tier*2,tier*2+1
                levels=np.intersect1d(j[:,i],j[:,k])
                assert len(levels)
                totals=[]
                for cell in (i,k):
                    mask=np.isin(j[:,cell],levels)
                    compact=np.searchsorted(levels,j[mask,cell])
                    c=local[mask]
                    assert (c>=0).all()
                    count=np.zeros((len(cs),len(levels)))
                    delta=count.copy()
                    denom=count.copy()
                    np.add.at(count,(c,compact),1)
                    np.add.at(delta,(c,compact),d[mask,cell])
                    np.add.at(denom,(c,compact),g[mask])
                    totals.append((W@count,W@delta,W@denom))
                common=np.minimum(totals[0][0],totals[1][0])
                mass=common.sum(1)
                assert mass[0]>0
                counts[tier]+=mass[0]
                j_sum[tier]+=common[0]@levels
                for n,delta,den in totals:
                    weights=np.divide(common,n,out=np.zeros_like(common),where=n>0)
                    D=(weights*delta).sum(1);G=(weights*den).sum(1)
                    rr.append(np.divide(D,G,out=np.full(D.shape,np.nan),where=(mass>0)&(G>0)))
                    gg.append(np.divide(G,mass,out=np.full(G.shape,np.nan),where=mass>0))
            r_bands.append(np.column_stack(rr));denom_bands.append(np.column_stack(gg))
        else:
            counts[0]+=int(eligible.sum())
            j_sum[0]+=j[eligible,0].sum()
            j_sum[1]+=j[eligible,1].sum()
            if not eligible.any():
                continue
            totals=np.zeros((len(cs),4))
            np.add.at(totals,local[eligible],np.column_stack((np.ones(eligible.sum()),g[eligible],d[eligible,:2])))
            n,den,l0,l1=(W@totals).T
            mean_den=np.divide(den,n,out=np.full(den.shape,np.nan),where=n>0)
            v=np.column_stack([np.divide(a,den,out=np.full(a.shape,np.nan),where=(n>0)&(den>0)) for a in (l0,l1)])
            denom_bands.append(np.column_stack((mean_den,mean_den)))
            r_bands.append(v)
    jaccards=(list(j_sum/counts) if matched else list(j_sum/counts[0]))
    represented=[ph for ph,mask in zip(PHENS,masks) if mask.any()]
    lower_denoms={ph:min(float(np.quantile(col[np.isfinite(col)],.025)) for col in d.T)
                  for ph,d in zip(represented,denom_bands)}
    stable=len(r_bands)==5 and all(np.isfinite(g[0]).all() and g[0].min()>0 for g in denom_bands)
    stable=stable and all(v>0 for v in lower_denoms.values())
    if stable:
        ratios=np.mean(r_bands,axis=0)
        low=ratios[:,0]-ratios[:,1]
        inter=ratios[:,2]-ratios[:,3]-low if matched else None
        valid=int(np.isfinite(low[1:]).sum())
        return dict(n=counts.astype(int).tolist(),jaccards=jaccards,R1=float(ratios[0,0]),R0=float(ratios[0,1]),
                    EL=(float(low[0]),interval(low[1:])),I=(float(inter[0]),interval(inter[1:])) if matched else (None,None),
                    stable=True,finite_draws=valid,clusters=sample_clusters,den_lower=lower_denoms)
    return dict(n=counts.astype(int).tolist(),jaccards=jaccards,R1=None,R0=None,EL=(None,None),I=(None,None),
                stable=False,finite_draws=0,clusters=sample_clusters,den_lower=lower_denoms)

def overlap_metrics(data,overlaps):
    report={"a":{},"b":{}}
    for model,(p,_) in data.items():
        report["a"][model]={}
        report["b"][model]={}
        pooled=np.zeros(4,dtype=int)
        for era,direction in DIR.items():
            cells=obs_by_class(p,era,overlaps)
            result={}
            for method in ("matched", "low", "zero"):
                result[method] = broad_result(cells, method)
            report["a"][model][direction]=result
            ids=np.concatenate([p.indices[era,h].reshape(-1,2) for h in PHENS])
            c=p.clean[ids].mean(1)
            raw={name:p.margin(p.logs[name])[ids].mean(1) for name in
                 ("K32_S1_H","K32_S1_L","K32_S0_L",*(f"random{i}_S1_L" for i in range(3)))}
            controls=(c<0)&(raw["K32_S0_L"]<0)
            for i in range(3):
                controls&=raw[f"random{i}_S1_L"]<0
            H=controls&(raw["K32_S1_H"]>0)
            L=controls&(raw["K32_S1_L"]>0)
            counts=np.array([(H&L).sum(),(H&~L).sum(),(~H&L).sum(),(~H&~L).sum()])
            assert counts.sum()==len(ids)==3224
            assert counts[1]==sum(controls&(raw["K32_S1_H"]>0)&(raw["K32_S1_L"]<0))
            pooled+=counts
            report["b"][model][direction]=counts.tolist()
        assert pooled.sum()==6448 and pooled[1]==(61 if model=="Qwen3-8B" else 76)
    return report

def heldout_groups(data):
    from interventions.heldout_runner import CONDITIONS
    design_path=OUT/"construction_design.json"
    design=read(design_path)
    assert design["dataset_sha256"]==dataset_sha256(DATA)
    report={}
    for model,(p,_) in data.items():
        folder=OUT/model
        ds=read(folder/"completed.json")
        assert ds["manifest"]["design_sha256"]==sha(design_path)
        assert ds["selection_sha256"]==sha(folder/"heldout_selection.json")
        assert ds["logits_sha256"]==sha(folder/"heldout_logits.npz")
        choice=read(folder/"heldout_selection.json")["selection"]
        for k,v in choice.items():
            e,ph=k.split(":")
            forms=[a for a in design["selection"]["discovery"] if (a["era"],a["class"])==(e,ph)]
            assert v["readouts"]==4*len(forms)
            assert len(v["features"])==32 and all(len(r)==32 and not set(r)&set(v["features"]) for r in v["random_sets"])
        with np.load(folder/"heldout_logits.npz") as z:
            rows=z["rows"]
            assert len(rows)==ds["readouts"]==4*len(design["selection"]["test"])
            assert all(z[n].shape==(len(rows),2) and np.isfinite(z[n]).all() for n in (*CONDITIONS,"clean"))
            mags={n:(z[n][:,0].astype(float)-z[n][:,1].astype(float))*p.sign[rows] for n in (*CONDITIONS,"clean")}
            fresh=np.array(z["clean"])
        _,index=pair_axes(p)
        location={int(i):j for j,i in enumerate(rows)}
        peers=[location[index[(row["rid"],row["era"],1-row["state"],row["form"],row["order"])]]
               for i in rows for row in (p.items[i],)]
        gap=(fresh[peers,0].astype(float)-fresh[peers,1].astype(float))*p.sign[rows]-mags["clean"]
        table=[]
        for ph,label in zip(PHENS[:2],("Negation (Held-out Markers)","Quantifier (Direct → Double-Neg)")):
            for e,di in DIR.items():
                block=defaultdict(lambda:defaultdict(list))
                for ix,pos in enumerate(rows):
                    x=p.items[pos]
                    if (x["era"],x["class"])==(e,ph):
                        block[x["rid"]][x["state"],x["form"]].append(ix)
                retain={v["rid"] for v in design["selection"]["test"] if (v["era"],v["class"])==(e,ph)}
                assert retain==set(block)
                matrix=[]
                groups=sorted(block)
                for rid in groups:
                    values=[]
                    for ids in block[rid].values():
                        assert len(ids)==2
                        c=mags["clean"][ids].mean()
                        lev=(mags["S1_L"][ids].mean()-c,mags["S0_L"][ids].mean()-c,
                             np.mean([mags[f"random{i}"][ids].mean()-c for i in range(3)]))
                        values.append((float(c<0),gap[ids].mean(),*lev))
                    matrix.append(np.mean(values,axis=0))
                a=np.asarray(matrix)
                cs=sorted(set(p.clusters[r] for r in groups))
                clusters=np.asarray([p.clusters[r] for r in groups])
                units=[np.flatnonzero(clusters==c) for c in cs]
                rng=np.random.default_rng(42)
                draw=np.stack([a[np.concatenate([units[j] for j in rng.integers(0,len(cs),len(cs))])].mean(0)
                               for _ in range(BOOTSTRAPS)])
                point=a.mean(axis=0)
                def estimate(col):
                    return recovery(col@point,point[1],draw@col,draw[:,1])
                el=estimate(np.array([0,0,1,-1,0]))
                adjusted=estimate(np.array([0,0,1,0,-1]))
                r_est=[estimate(np.eye(5)[i]) for i in (2,3,4)]
                summary={k:[x,y] for k,(x,y) in zip(("S1","S0","Rand","EL","against_random"),[*r_est,el,adjusted])}
                summary.update(n=len(groups),clusters=len(cs),clean=float(point[0]))
                table.append(summary)
        report[model]=table
    return report

def main(phase):
    records={r["record_id"]:r for r in jsonl(DATA/"test/records.jsonl")}
    variants={v["variant_id"]:v for v in jsonl(DATA/"test/variants.jsonl")}
    data={model:archive_inputs(model) for model in MODELS}
    if phase == "overlap":
        dump(OUT / "phenomenon_metrics.json", phenomenon_metrics(data, records))
        overlaps = overlap_rows(data, records, variants)
        dump(OUT / "overlap_metrics.json", overlap_metrics(data, overlaps))
    else:
        dump(OUT / "heldout_metrics.json", heldout_groups(data))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("overlap","heldout"))
    main(p.parse_args().phase)
