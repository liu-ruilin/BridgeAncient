from shared.common import *
from feature_analysis.localize_features import pack
from sae_training.topk_ln import TopKSAE
from shared.models import answer_token_ids, encode_offsets, load_model, load_tokenizer, prompt_for
from shared.anchors import token_at
import argparse,torch,numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM
PHENS=['negation_scope','quantification','temporal_aspect','causal_conditional','adversative_concessive']
DUAL_ANCHOR = "focus_and_sentence_end"

def write_dual(hidden, batch, focus, end, values, *, replace=False):
    patched = hidden.clone()
    distinct = focus != end
    distinct_batch, distinct_end = batch[distinct], end[distinct]
    if replace:
        patched[batch, focus] = values[:, 0]
        patched[distinct_batch, distinct_end] = values[distinct, 1]
    else:
        patched[batch, focus] += values[:, 0]
        patched[distinct_batch, distinct_end] += values[distinct, 1]
    return patched

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True);ap.add_argument('--dataset',required=True);ap.add_argument('--selection-run',required=True)
    ap.add_argument('--run-id',required=True);ap.add_argument('--split',choices=['dev','test'],default='dev')
    ap.add_argument('--parents-per-class',type=int,default=20);ap.add_argument('--batch',type=int,default=16)
    ap.add_argument('--prepare-only',action='store_true')
    ap.add_argument('--layer', required=True, type=int, choices=(7, 13, 14, 16, 19, 27))
    ap.add_argument('--sae-tag', required=True)
    ap.add_argument('--protocol', type=Path, default=Path('configs/layer_protocol.json'))
    a=ap.parse_args();seed();torch.set_num_threads(6)
    layer=a.layer
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    d=safe(ROOT / a.dataset);out=safe(WORK/'outputs'/('intervention_'+a.run_id+'_'+a.model))
    out.mkdir(parents=True,exist_ok=True)
    if (out/'completed.json').exists():raise RuntimeError('Completed result exists; refusing overwrite')
    selection_dir=WORK/'outputs'/('discovery_'+a.selection_run+'_'+a.model)
    assert (selection_dir/'completed.json').exists()
    selection_config=json.loads((selection_dir/'completed.json').read_text())
    assert selection_config['model']==a.model and selection_config['scope']=='frozen_discovery_selection'
    assert selection_config['feature_selection_complete'] and selection_config['layer']==layer
    assert selection_config['dataset_records_sha256']==sha(d/'discovery/records.jsonl'),'Discovery records differ from frozen selection'
    assert selection_config['dataset_variants_sha256']==sha(d/'discovery/variants.jsonl'),'Discovery variants differ from frozen selection'
    anchor=selection_config.get('anchor','sentence_end')
    assert anchor in ('sentence_end', DUAL_ANCHOR), anchor
    dual=anchor==DUAL_ANCHOR
    selection_path=selection_dir/'selected_features.json'
    selection_sha=sha(selection_path)
    if dual:
        assert selection_config['dataset_sha256']==dataset_sha256(d),'Dual selection uses a different frozen dataset'
        assert selection_config['selected_features_sha256']==selection_sha,'Dual feature selection hash mismatch'
    sel=json.loads(selection_path.read_text())
    assert set(sel)=={f'{era}:{phen}' for era in 'CM' for phen in PHENS}
    for group in sel.values():
        budget=group['budgets']['32']
        chosen=budget['features']
        controls=budget['random_sets']
        assert len(chosen)==len(set(chosen))==32
        assert len(controls)==len({tuple(c) for c in controls})==3
        assert all(len(c)==len(set(c))==32 and not set(chosen)&set(c) for c in controls)
        assert all(0<=j<16384 for features in [chosen,*controls] for j in features)
    records=list(jsonl(d/a.split/'records.jsonl'))
    if a.split=='dev' and a.parents_per_class:
        rng=np.random.default_rng(42);chosen=[]
        for ph in PHENS:
            rr=[r for r in records if r['focal_factor']==ph];rng.shuffle(rr);seen=set();first=[]
            for r in rr:
                if r['subtype'] not in seen:first.append(r);seen.add(r['subtype'])
            ids={r['record_id'] for r in first};chosen.extend((first+[r for r in rr if r['record_id'] not in ids])[:a.parents_per_class])
        records=chosen
    records={r['record_id']:r for r in records}
    tok=load_tokenizer(a.model);tok.pad_token=tok.eos_token
    items=[];variants={}
    for v in jsonl(d/a.split/'variants.jsonl'):
        if v['record_id'] not in records:continue
        suffix=v['variant_id'].rsplit(':',1)[-1]
        if suffix not in [e+str(s)+f for e in 'CM' for s in (0,1) for f in 'AB']:continue
        variants[v['variant_id']]=v;r=records[v['record_id']]
        if dual:
            text=v['text']
            spans=v['focal_evidence']
            assert spans and all(0<=x['start']<x['end']<=len(text) and
                                 text[x['start']:x['end']]==x['text'] for x in spans),v['variant_id']
            evidence_end=max(x['end'] for x in spans)
        for order in (0,1):
            content=f"文本：{v['text']}\n问题：{r['focal_question']}\nA. {r['focal_options'][str(order)]}\nB. {r['focal_options'][str(1-order)]}\n请只回答 A 或 B。"
            prompt=prompt_for(tok,a.model,content)
            enc=encode_offsets(tok,prompt);end=prompt.index('文本：')+3+len(v['text'])-1
            pos=[i for i,(x,y) in enumerate(enc['offset_mapping']) if x<=end<y][-1]
            assert enc['offset_mapping'][pos][1]<=prompt.index('问题：')
            item={'rid':r['record_id'],'vid':v['variant_id'],'era':v['side'],'state':int(v['state']),
                'form':suffix[-1],'order':order,'class':r['focal_factor'],
                'subtype':r['subtype'],'cluster':r['split_cluster_id'],'ids':enc['input_ids'],'pos':pos}
            if dual:
                focus=token_at(enc['offset_mapping'],prompt.index(content)+len('文本：')+evidence_end-1)
                assert 0<=focus<=pos,v['variant_id']
                item['focus_pos']=focus
            items.append(item)
    items.sort(key=lambda x:(len(x['ids']),x['vid'],x['order']))
    idx={(x['rid'],x['era'],x['state'],x['form'],x['order']):i for i,x in enumerate(items)}
    assert len(items)==16*len(records) and len(idx)==len(items)
    from data_preparation.form_controls import IMPLEMENTATION, assign, load_form_assignments

    mapping = load_form_assignments(d, a.split, variants)
    within = {}
    within_invalid = 0
    for rid in records:
        for era in "CM":
            for form in "AB":
                pair = assign(variants, rid, era, era, form)
                within[rid, era, form] = {"H": pair["high_family"], "L": pair["low_family"]}
                within_invalid += not pair["state_invariant_order_valid"]
    if a.split=='test':
        assert len(mapping)==4*len(records),'Incomplete Test form mapping'
        assert all(v['state_invariant_order_valid'] for v in mapping.values()),'Invalid cross-era ordering'
        assert within_invalid==0,'Invalid same-era ordering'
    donors={};conditions=[]
    for sem in (0,1):
        for form in 'HL':conditions.append({'name':f'K32_S{sem}_{form}','mode':'selected','k':32,'sem':sem,'form':form,'cross':True})
    for form in 'HL':conditions.append({'name':'within_K32_S1_'+form,'mode':'selected','k':32,'sem':1,'form':form,'cross':False})
    for rep in range(3):conditions.append({'name':f'random{rep}_S1_L','mode':'random','k':32,'rep':rep,'sem':1,'form':'L','cross':True})
    for mode in ['dense','all_sae']:conditions.append({'name':mode+'_S1_L','mode':mode,'sem':1,'form':'L','cross':True})
    conditions.append({'name':'ablate_K32','mode':'ablate','k':32})
    for rep in range(3):conditions.append({'name':f'ablate_random{rep}','mode':'ablate_random','rep':rep,'k':32})
    for k in (8,128):
        for form in 'HL':conditions.append({'name':f'K{k}_S1_{form}','mode':'selected','k':k,'sem':1,'form':form,'cross':True})
    protocol_path=safe(WORK/a.protocol)
    protocol=json.loads(protocol_path.read_text())
    if a.protocol != Path('configs/layer_protocol.json'):
        assert a.layer in protocol['layers'], 'Protocol is not defined for this layer'
    keep=set(protocol['conditions'])
    conditions=[c for c in conditions if c['name'] in keep]
    assert {c['name'] for c in conditions}==keep
    for c in conditions:
        if c['mode'].startswith('ablate'):continue
        ids=[]
        for x in items:
            era=('M' if x['era']=='C' else 'C') if c['cross'] else x['era']
            mp=mapping[x['rid'],x['era'],x['form']]
            f=mp['high_family' if c['form']=='H' else 'low_family'] if c['cross'] else within[x['rid'],x['era'],x['form']][c['form']]
            state=1-x['state'] if c['sem'] else x['state']
            ids.append(idx[x['rid'],era,state,f,x['order']])
        donors[c['name']]=np.array(ids)
    for x in items:
        y=items[idx[x['rid'],x['era'],x['state'],x['form'],1-x['order']]]
        assert x['ids'][:x['pos']+1]==y['ids'][:y['pos']+1]
        assert x['pos']==y['pos']
        if dual:
            assert x['focus_pos']==y['focus_pos']
    coincident=sum(x['focus_pos']==x['pos'] for x in items) if dual else 0
    ckpath=WORK/'sae'/(a.model+a.sae_tag)/f'layer_{layer:02d}.pt'
    assert selection_config['sae_sha256']==sha(ckpath),'SAE differs from frozen feature selection'
    signature={'model':a.model,'layer':layer,'split':a.split,'dataset_records_sha256':sha(d/a.split/'records.jsonl'),
        'dataset_variants_sha256':sha(d/a.split/'variants.jsonl'),'mapping_sha256':sha(d/'form_assignments.jsonl'),
        'selection_sha256':selection_sha,'sae_sha256':sha(ckpath),'code_sha256':sha(Path(__file__)),
        'parents':len(records),'readouts':len(items),'batch':a.batch,'seed':42,'precision':'FP32 TF32 off',
        'scope':'Dev diagnostic, not formal Test results' if a.split=='dev' else 'formal Test interventions',
        'protocol_sha256':sha(protocol_path),'protocol_name':protocol['name'],'form_implementation':IMPLEMENTATION,'form_code_sha256':sha(WORK/'data_preparation'/'form_controls.py'),'within_invalid_configs':within_invalid,
        'conditions':conditions,'same_era_selection':'same source-era group as corresponding cross-era comparison',
        'anchor':anchor,'same_feature_indices_at_both_sites':dual,
        'coincident_receiver_rule':'write the donor focus direction once' if dual else None}
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==signature,'Resume mismatch'
    else:dump(out/'config.json',signature)
    dump(out/'items.json',[{k:v for k,v in x.items() if k!='ids'} for x in items])
    dump(out/'preflight.json',{'passed':True,'parents':len(records),'readouts':len(items),'conditions':len(conditions),
        'condition_names':[c['name'] for c in conditions],'anchor':anchor,
        'coincident_readouts':coincident,'effective_positions':len(items)*(2 if dual else 1)-coincident,
        'donor_pairs_checked':sum(len(x) for x in donors.values()),
        'question_option_not_in_donor_prefix':True,'form_failures_retained':sum(not mapping[x['rid'],x['era'],x['form']]['state_invariant_order_valid'] for x in items)})
    if a.prepare_only:print('PREFLIGHT_COMPLETE',flush=True);return
    model=load_model(a.model,torch.float32)
    model.requires_grad_(False);model.config.use_cache=False
    ck=torch.load(ckpath,map_location='cpu',weights_only=True)
    assert ck['layer']==layer and ck['config']['model']==a.model and ck['config']['k']==128
    sae=TopKSAE(k=ck['config']['k']).cuda()
    sae.load_state_dict(ck['state']);sae.eval();sae.requires_grad_(False)
    labels=answer_token_ids(tok)
    labelids=torch.tensor(labels,device='cuda');head=model.get_output_embeddings()
    def project(h,mask,bi):return torch.nn.functional.linear(h[bi,mask.sum(1)-1],head.weight[labelids],head.bias[labelids] if getattr(head,'bias',None) is not None else None)
    @torch.no_grad()
    def forward(ids,mask):return model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
    hf=out/'anchor_hidden.npy';cf=out/'clean_logits.npy'
    hidden_shape=(len(items),2,4096) if dual else (len(items),4096)
    if hf.exists() and cf.exists():
        hidden=torch.from_numpy(np.load(hf));clean=np.load(cf)
        assert tuple(hidden.shape)==hidden_shape and clean.shape==(len(items),2)
    else:
        hidden=torch.empty(hidden_shape);clean=np.empty((len(items),2),np.float32)
        for st in range(0,len(items),a.batch):
            batch=items[st:st+a.batch];ids,mask,bi,pos=pack(batch,tok)
            if dual:
                focus=torch.tensor([x['focus_pos'] for x in batch],device=pos.device)
                site_index=torch.stack((focus,pos),dim=1)
            def capture(m,aa,o):
                h=o[0] if isinstance(o,tuple) else o
                vectors=h[bi[:,None],site_index] if dual else h[bi,pos]
                hidden[st:st+len(batch)]=vectors.detach().cpu()
            hk=model.model.layers[layer-1].register_forward_hook(capture)
            try:clean[st:st+len(batch)]=project(forward(ids,mask),mask,bi).cpu().numpy()
            finally:hk.remove()
        np.save(hf,hidden.numpy());np.save(cf,clean);print('ANCHORS_COMPLETE',flush=True)
    statepath=out/'progress.json';logpath=out/'logits.npz'
    if statepath.exists():
        state=json.loads(statepath.read_text());z=np.load(logpath);logs={key:z[key] for key in z.files};start=state['next']
    else:
        state={'next':0,'cache_enabled':True,'checks':{}};logs={'clean':clean}
        logs.update({c['name']:np.full((len(items),2),np.nan,np.float32) for c in conditions});start=0
    for st in range(start,len(items),a.batch):
        batch=items[st:st+a.batch];bs=len(batch);ids,mask,bi,pos=pack(batch,tok);saved=[]
        if dual:
            focus=torch.tensor([x['focus_pos'] for x in batch],device=pos.device)
        def capture(m,aa,o):
            h=o[0] if isinstance(o,tuple) else o;saved.append((h.detach().clone(),isinstance(o,tuple)))
        hk=model.model.layers[layer-1].register_forward_hook(capture)
        try:baseline=project(forward(ids,mask),mask,bi).cpu().numpy()
        finally:hk.remove()
        err=float(np.abs(baseline-clean[st:st+bs]).max());assert err==0,('clean replay',err)
        with torch.no_grad():zr=sae.encode(hidden[st:st+bs].cuda())
        donor_z={}
        for c in conditions:
            mode=c['mode']
            if not mode.startswith('ablate'):
                dd=donors[c['name']][st:st+bs];key=tuple(dd.tolist())
                if key not in donor_z:
                    with torch.no_grad():donor_z[key]=sae.encode(hidden[dd].cuda())
                zd=donor_z[key]
            if mode=='dense':
                delta=hidden[dd].cuda()
                if not dual:
                    delta=delta-hidden[st:st+bs].cuda()
            elif mode=='all_sae':delta=(zd-zr)@sae.decoder
            else:
                selected=[]
                for x in batch:
                    source='M' if x['era']=='C' else 'C'
                    b=sel[source+':'+x['class']]['budgets'][str(c['k'])]
                    selected.append(b['random_sets'][c['rep']] if 'random' in mode else b['features'])
                jj=torch.tensor(selected,device='cuda')
                difference=-zr if mode.startswith('ablate') else zd-zr
                if dual:
                    dv=difference.gather(2,jj[:,None,:].expand(-1,2,-1))
                    delta=torch.einsum('bsk,bkd->bsd',dv,sae.decoder[jj])
                else:
                    dv=difference.gather(1,jj)
                    delta=torch.einsum('bk,bkd->bd',dv,sae.decoder[jj])
            def patch(m,aa,o):
                h=o[0] if isinstance(o,tuple) else o
                if dual:
                    h=write_dual(h,bi,focus,pos,delta,replace=mode=='dense')
                else:
                    h=h.clone()
                    h[bi,pos]+=delta
                return (h,)+o[1:] if isinstance(o,tuple) else h
            hk=model.model.layers[layer-1].register_forward_hook(patch)
            try:
                ref=project(forward(ids,mask),mask,bi) if st==0 or not state['cache_enabled'] else None
                if state['cache_enabled']:
                    h0,tup=saved[0];originals=[]
                    def identity(hidden_states,*aa,**kw):return (hidden_states,) if tup else hidden_states
                    def restore(hidden_states,*aa,**kw):return (h0,) if tup else h0
                    try:
                        for k in range(layer):
                            b=model.model.layers[k];originals.append((b,b.forward));b.forward=restore if k==layer-1 else identity
                        lg=project(forward(ids,mask),mask,bi)
                    finally:
                        for b,fn in originals:b.forward=fn
                    if ref is not None:
                        err=float((ref-lg).abs().max());state['checks'][c['name']]=err
                        if err!=0:state['cache_enabled']=False;lg=ref
                else:lg=ref
                logs[c['name']][st:st+bs]=lg.cpu().numpy()
            finally:hk.remove()
        state['next']=st+bs
        if (st//a.batch)%16==0 or state['next']==len(items):
            tmp=out/'logits.tmp.npz';np.savez(tmp,**logs);tmp.replace(logpath);dump(statepath,state)
            print('INTERVENTIONS',state['next'],len(items),flush=True)
        del zr,donor_z,saved
    assert all(np.isfinite(x).all() for x in logs.values())
    dump(out/'completed.json',{**signature,'checks':state,'cross_era_interventions_complete':True})
    print('INTERVENTIONS_COMPLETE',flush=True)
if __name__=='__main__':main()
