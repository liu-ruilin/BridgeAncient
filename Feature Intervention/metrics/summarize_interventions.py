from shared.common import *
import numpy as np,argparse
from collections import defaultdict
PHENS=['negation_scope','quantification','temporal_aspect','causal_conditional','adversative_concessive']
BOOTSTRAPS=2000

def interval(draws):
    finite=draws[np.isfinite(draws)]
    return np.quantile(finite,[.025,.975]).tolist() if len(finite) else None

def recovery(delta,gap,delta_draws,gap_draws):
    gap_low=np.quantile(gap_draws,.025)
    if gap<=0 or gap_low<=0:
        return None,None
    draws=np.divide(delta_draws,gap_draws,out=np.full_like(delta_draws,np.nan),where=gap_draws!=0)
    return float(delta/gap),interval(draws)

def direction_macro(cells):

    names=sorted({v for cell in cells for v in cell['clusters']})
    ci={name:i for i,name in enumerate(names)}
    rng=np.random.default_rng(42)
    weights=rng.multinomial(len(names),np.full(len(names),1/len(names)),size=BOOTSTRAPS)
    class_summaries=[]
    for cell in cells:
        counts=weights[:,[ci[c] for c in cell['clusters']]]
        total=counts.sum(axis=1)
        means={}
        for key,array in cell['arrays'].items():
            point=array.mean(axis=0)
            draws=np.divide(counts@array,total[:,None],out=np.full((BOOTSTRAPS,array.shape[1]),np.nan),
                            where=total[:,None]>0)
            means[key]=(point,draws)
        class_summaries.append(means)
    results={}
    for key in class_summaries[0]:
        parts=[cell[key] for cell in class_summaries]
        point=np.mean([p for p,_ in parts],axis=0)
        draws=np.mean([b for _,b in parts],axis=0)
        valid=[np.isfinite(b[:,1]) for _,b in parts]
        stable=all(mask.any() and p[1]>0 and np.quantile(b[mask,1],.025)>0
                   for (p,b),mask in zip(parts,valid))
        r,rci=None,None
        if stable:
            ratios=[np.divide(b[:,0],b[:,1],out=np.full(BOOTSTRAPS,np.nan),where=b[:,1]!=0)
                    for _,b in parts]
            r=float(np.mean([p[0]/p[1] for p,_ in parts]))
            rci=interval(np.mean(ratios,axis=0))
        results[key]={'delta_LD':float(point[0]),'delta_LD_CI95':interval(draws[:,0]),'R':r,'R_CI95':rci}
        if len(point)>2:
            results[key].update(donor_accuracy=float(point[2]),donor_accuracy_CI95=interval(draws[:,2]),
                                donor_baseline_accuracy=float(point[3]),clean_accuracy=float(point[4]),
                                accuracy_change_pp=float(100*(point[2]-point[3])))
    return {'class_weights':'one fifth each','resampled_source_clusters':len(names),'results':results}

def summarize(folder):
    cfg=json.loads((folder/'completed.json').read_text());items=json.loads((folder/'items.json').read_text());z=np.load(folder/'logits.npz')
    ix={(x['rid'],x['era'],x['state'],x['form'],x['order']):i for i,x in enumerate(items)}
    opposite=np.array([ix[x['rid'],x['era'],1-x['state'],x['form'],x['order']] for x in items])
    target_labels=np.array([answer_index(items[i]) for i in opposite]);sign=np.where(target_labels==0,1.,-1.)
    ld=lambda a:(a[:,0].astype(float)-a[:,1].astype(float))*sign
    clean=ld(z['clean']);counter=ld(z['clean'][opposite]);gap=counter-clean
    units=defaultdict(list)
    for i,x in enumerate(items):units[x['rid'],x['era'],x['state'],x['form']].append(i)
    conditions={c['name']:c for c in cfg['conditions']}
    rows={};paired={};macro={}
    for era in 'CM':
        class_cells=[]
        for ph in PHENS:
            keys=[k for k,v in units.items() if items[v[0]]['era']==era and items[v[0]]['class']==ph]
            parentids=sorted({k[0] for k in keys});pi={r:i for i,r in enumerate(parentids)}
            grouped=defaultdict(list)
            for k in keys:grouped[k[0]].append(units[k])
            arrays={}
            for name,c in conditions.items():
                pred=ld(z[name]);values=[]
                ablation=c['mode'].startswith('ablate');target=c.get('sem',0)==1
                for rid in parentids:
                    v=[]
                    for ids in grouped[rid]:
                        assert len(ids)==2
                        base=clean[ids].mean();patched=pred[ids].mean();denom=gap[ids].mean()

                        donor_acc=float(patched>0) if target else float(patched<0)
                        baseline_acc=float(base>0) if target else float(base<0)
                        clean_acc=float(base<0)
                        v.append([patched-base,denom,donor_acc,baseline_acc,clean_acc])
                    values.append(np.mean(v,axis=0))
                arrays[name]=np.array(values)
            clusters={rid:next(x['cluster'] for x in items if x['rid']==rid) for rid in parentids}
            cs=sorted(set(clusters.values()));cluster_indices=[np.array([pi[r] for r in parentids if clusters[r]==c]) for c in cs]
            rng=np.random.default_rng(42);draws=[np.concatenate([cluster_indices[j] for j in rng.integers(0,len(cs),len(cs))]) for _ in range(BOOTSTRAPS)]
            cell={}
            for name,val in arrays.items():
                point=val.mean(0);bs=np.array([val[ids].mean(0) for ids in draws]);ci=np.quantile(bs,[.025,.975],axis=0)
                r,rci=recovery(point[0],point[1],bs[:,0],bs[:,1])
                cell[name]={'N':len(parentids),'clusters':len(cs),'delta_LD':float(point[0]),'delta_LD_CI95':ci[:,0].tolist(),
                    'counterfactual_gap':float(point[1]),'gap_CI95':ci[:,1].tolist(),
                    'R':r,'R_CI95':rci,
                    'donor_accuracy':float(point[2]),'donor_accuracy_CI95':ci[:,2].tolist(),'donor_baseline_accuracy':float(point[3]),
                    'accuracy_change_pp':float(100*(point[2]-point[3])),'clean_accuracy':float(point[4])}
            rows[era+':'+ph]=cell
            contrasts={}
            diffs={
                'S1L_minus_S0L':arrays['K32_S1_L'][:,0]-arrays['K32_S0_L'][:,0],
                'S1L_minus_random':arrays['K32_S1_L'][:,0]-np.mean([arrays[f'random{i}_S1_L'][:,0] for i in range(3)],axis=0)}
            if 'K32_S1_H' in conditions:
                diffs['S1H_minus_S1L']=arrays['K32_S1_H'][:,0]-arrays['K32_S1_L'][:,0]
            if 'K32_S0_H' in conditions:
                diffs['S0H_minus_S0L']=arrays['K32_S0_H'][:,0]-arrays['K32_S0_L'][:,0]
            gaps=arrays['K32_S1_L'][:,1]
            gap_draws=np.array([gaps[j].mean() for j in draws])
            for name,dv in diffs.items():
                bs=np.array([dv[j].mean() for j in draws])
                r,rci=recovery(dv.mean(),gaps.mean(),bs,gap_draws)
                contrasts[name]={'delta_LD_difference':float(dv.mean()),'CI95':interval(bs),
                                 'R_difference':r,'R_difference_CI95':rci}
            paired[era+':'+ph]=contrasts
            class_cells.append({'clusters':[clusters[r] for r in parentids],
                'arrays':{**arrays,**{name:np.column_stack((dv,gaps)) for name,dv in diffs.items()}}})
        macro[era]=direction_macro(class_cells)
    dump(folder/'summary.json',{'scope':cfg['scope'],'accuracy':'average semantic-aligned A/B order logits first; no correctness filtering',
        'bootstrap':'source clusters paired, 2000 repetitions, seed42','rows':rows,'paired_comparisons':paired,
        'five_class_macro_by_recipient_era':macro,
        'formal_conclusion_ready':cfg['split']=='test'})
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder');a=p.parse_args();summarize(safe(WORK/a.folder))
