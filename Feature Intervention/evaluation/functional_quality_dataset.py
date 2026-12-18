from shared.common import *
import argparse,torch,numpy as np,sys,time
from transformers import AutoTokenizer,AutoModelForCausalLM
from sae_training.topk_ln import TopKSAE
PHENS=['negation_scope','quantification','temporal_aspect','causal_conditional','adversative_concessive']
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--dataset',required=True);ap.add_argument('--run-id',required=True);ap.add_argument('--sae-tag',default='-tokenln');ap.add_argument('--prepare-only',action='store_true');ap.add_argument('--layers',default='14');ap.add_argument('--batch',type=int,default=16);ap.add_argument('--parents-per-class',type=int,default=20);ap.add_argument('--record-ids',nargs='+');args=ap.parse_args()
    seed();torch.set_num_threads(6);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dataset=safe(ROOT / args.dataset);out=WORK/'outputs'/('quality_'+args.run_id+'_'+args.model);out.mkdir(parents=True, exist_ok=True)
    if not args.prepare_only and (out/'report.json').exists():raise RuntimeError('Completed quality results exist; use a new version, refusing overwrite')
    records=list(jsonl(dataset/'dev/records.jsonl'));sel=[];rng=np.random.default_rng(42)
    for ph in PHENS:
        rs=[r for r in records if r['focal_factor']==ph];rng.shuffle(rs)
        seen=set();first=[]
        for r in rs:
            if r['subtype'] not in seen:first.append(r);seen.add(r['subtype'])
        ids={r['record_id'] for r in first};sel.extend((first+[r for r in rs if r['record_id'] not in ids])[:args.parents_per_class])
    if args.record_ids:
        supplied=set(args.record_ids)
        assert len(supplied)==len(args.record_ids),'Duplicate explicit Dev IDs'
        sel=[r for r in records if r['record_id'] in supplied]
        assert {r['record_id'] for r in sel}==supplied,'Unknown explicit Dev IDs'
    records={r['record_id']:r for r in sel}
    tok=AutoTokenizer.from_pretrained(str(MODEL_ROOT / args.model),local_files_only=True)
    tok.pad_token=tok.eos_token
    items=[]
    for v in jsonl(dataset/'dev/variants.jsonl'):
        suf=v['variant_id'].rsplit(':',1)[-1]
        if v['record_id'] not in records or suf not in ['C0','C1','C0p','C1p','M0','M1','M0p','M1p','C0A','C1A','C0B','C1B','M0A','M1A','M0B','M1B']:continue
        r=records[v['record_id']]
        for order in (0,1):
            content=f"文本：{v['text']}\n问题：{r['focal_question']}\nA. {r['focal_options'][str(order)]}\nB. {r['focal_options'][str(1-order)]}\n请只回答 A 或 B。"
            prompt=content+'\n答案：' if args.model.endswith('-Base') else tok.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            enc=tok(prompt,add_special_tokens=False,return_offsets_mapping=True)
            end=prompt.index('文本：')+3+len(v['text'])-1
            pos=[i for i,(a,b) in enumerate(enc['offset_mapping']) if a<=end<b][-1]
            assert enc['offset_mapping'][pos][1]<=prompt.index('问题：'),'Anchor token overlaps question boundary'
            items.append({'rid':r['record_id'],'vid':v['variant_id'],'order':order,'era':v['side'],'state':int(v['state']),'form':'B' if suf.endswith(('p','B')) else 'A','class':r['focal_factor'],'cluster':r['split_cluster_id'],'ids':enc['input_ids'],'pos':pos})
    items.sort(key=lambda x:(len(x['ids']),x['vid'],x['order']))
    idx={(x['rid'],x['era'],x['state'],x['form'],x['order']):i for i,x in enumerate(items)}
    donors=[idx[(x['rid'],x['era'],1-x['state'],x['form'],x['order'])] for x in items]
    prefixes={}
    for x in items:
        prefix=x['ids'][:x['pos']+1]
        if x['vid'] in prefixes:assert prefixes[x['vid']]==prefix,'Donor sees option order'
        prefixes[x['vid']]=prefix
        x['anchor_token_id']=x['ids'][x['pos']]
        x['anchor_token']=tok.decode([x['anchor_token_id']])
    dump(out/'items_preflight.json',[{k:v for k,v in x.items() if k!='ids'} for x in items])
    if args.prepare_only:
        dump(out/'input_preflight.json',{'passed':True,'parents':len(records),'readouts':len(items),'answer_order_invariant_donor_prefix':True,'question_not_in_donor_prefix':True})
        print('INPUT_PREFLIGHT_OK',len(records),len(items),flush=True);return
    model=AutoModelForCausalLM.from_pretrained(str(MODEL_ROOT / args.model),local_files_only=True,torch_dtype=torch.float32,device_map='cuda',attn_implementation='sdpa').eval()
    model.requires_grad_(False);model.config.use_cache=False
    labels=[tok.encode(a,add_special_tokens=False) for a in 'AB'];assert all(len(v)==1 for v in labels)
    head=model.get_output_embeddings();rows=torch.tensor([v[0] for v in labels],device='cuda')
    saes={}
    for L in map(int,args.layers.split(',')):
        ck=torch.load(WORK/'sae'/(args.model+args.sae_tag)/f'layer_{L:02d}.pt',map_location='cpu',weights_only=False)
        s=TopKSAE(k=ck['config']['k']).cuda();s.load_state_dict(ck['state']);s.eval();saes[L]=s
    hidden={L:torch.empty(len(items),4096) for L in saes};logs={}
    prefix_cache={L:{} for L in saes};cache_status={'enabled':True,'checks':{}}
    @torch.no_grad()
    def run(condition,L=None):
        predictions=[]
        for st in range(0,len(items),args.batch):
            batch=items[st:st+args.batch];bs=len(batch);ml=max(len(x['ids']) for x in batch)
            ids=torch.full((bs,ml),tok.pad_token_id,device='cuda',dtype=torch.long);mask=torch.zeros_like(ids)
            for i,x in enumerate(batch):ids[i,:len(x['ids'])]=torch.tensor(x['ids'],device='cuda');mask[i,:len(x['ids'])]=1
            bi=torch.arange(bs,device='cuda');pos=torch.tensor([x['pos'] for x in batch],device='cuda')
            hs=[]
            def hook_factory(layer):
                def hook(m,a,o):
                    h=o[0] if isinstance(o,tuple) else o
                    if condition=='clean':
                        hidden[layer][st:st+bs]=h[bi,pos].float().cpu()
                        assert not isinstance(o,tuple) or len(o)==1,'Unsupported cached block output'
                        prefix_cache[layer][st]=(h.detach().clone(),isinstance(o,tuple))
                        return
                    s=saes[layer];r=h[bi,pos].float()
                    if condition=='reconstruct':v=s(r)
                    elif condition=='mean':v=s.raw_mean.expand_as(r)
                    elif condition=='zero_write':v=r+torch.zeros_like(r)
                    else:
                        d=hidden[layer][donors[st:st+bs]].cuda()
                        if condition=='dense_same_era':v=d
                        elif condition=='all_sae_same_era':v=r+(s.encode(d)-s.encode(r))@s.decoder
                        else:raise ValueError(condition)
                    h=h.clone();h[bi,pos]=v
                    return (h,)+o[1:] if isinstance(o,tuple) else h
                return hook
            for layer in saes if condition=='clean' else [L]:hs.append(model.model.layers[layer-1].register_forward_hook(hook_factory(layer)))
            try:
                reference=None
                if condition!='clean' and st==0:
                    reference=model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
                if condition!='clean' and cache_status['enabled']:
                    saved,tup=prefix_cache[L][st]
                    originals=[]
                    def identity(hidden_states,*a,**kw):
                        return (hidden_states,) if tup else hidden_states
                    def restore(hidden_states,*a,**kw):
                        return (saved,) if tup else saved
                    try:
                        for layeridx in range(L):
                            block=model.model.layers[layeridx];originals.append((block,block.forward))
                            block.forward=restore if layeridx==L-1 else identity
                        h=model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
                    finally:
                        for block,fn in originals:block.forward=fn
                    if reference is not None:
                        ref_last=reference[bi,mask.sum(1)-1];cache_last=h[bi,mask.sum(1)-1]
                        bias=head.bias[rows] if getattr(head,'bias',None) is not None else None
                        err=(torch.nn.functional.linear(ref_last,head.weight[rows],bias)-torch.nn.functional.linear(cache_last,head.weight[rows],bias)).abs().max().item()
                        cache_status['checks'][condition]=err
                        if err!=0:
                            cache_status['enabled']=False;h=reference
                            print('CACHE_DISABLED_NONZERO_ERROR',condition,err,flush=True)
                else:
                    h=reference if reference is not None else model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
                last=h[bi,mask.sum(1)-1]
                lg=torch.nn.functional.linear(last,head.weight[rows],head.bias[rows] if getattr(head,'bias',None) is not None else None)
                predictions.append(lg.float().cpu().numpy())
            finally:
                for h in hs:h.remove()
        return np.concatenate(predictions)
    logs['clean']=run('clean');print('clean complete',flush=True)
    for L in saes:
        for cond in ['zero_write','reconstruct','mean','dense_same_era','all_sae_same_era']:
            key=f'L{L}_{cond}';logs[key]=run(cond,L)
            np.savez(out/'logits.npz',**logs);print(key,'complete',flush=True)
    np.savez(out/'logits.npz',**logs)
    dump(out/'items.json',[{k:v for k,v in x.items() if k!='ids'} for x in items])
    def metrics(lg,ix):
        labels=np.array([answer_index(items[i]) for i in ix]);a=lg[ix].astype(np.float64)
        ce=np.logaddexp(a[:,0],a[:,1])-a[np.arange(len(ix)),labels]
        return {'accuracy':float((a.argmax(1)==labels).mean()),'CE':float(ce.mean())}
    result={'sae_k':next(iter(saes.values())).k,'sae_tag':args.sae_tag,'prefix_cache_validation':cache_status,'dataset':str(dataset),'dataset_records_sha256':sha(dataset/'dev/records.jsonl'),'dataset_variants_sha256':sha(dataset/'dev/variants.jsonl'),'normalization':'per_token_LN; de-normalized coefficients; receiver affine bias preserved','model':args.model,'parents':len(records),'readouts':len(items),'split':'dev','precision':'FP32 TF32 off','anchor':'last text token before question/options','scope':'sae_fidelity','layers':{}}
    for L in saes:
        entry={}
        for ph in [p for p in PHENS if any(x['class']==p for x in items)]+['all']:
            ix=np.array([i for i,x in enumerate(items) if ph=='all' or x['class']==ph]);c=metrics(logs['clean'],ix);r=metrics(logs[f'L{L}_reconstruct'],ix);m=metrics(logs[f'L{L}_mean'],ix)
            denom=m['CE']-c['CE']
            donor_labels=np.array([answer_index(items[donors[i]]) for i in ix])
            signs=np.where(donor_labels==0,1.,-1.)
            ld=lambda z:(z[ix,0]-z[ix,1])*signs
            base=ld(logs['clean']);counter=(logs['clean'][np.array(donors)[ix],0]-logs['clean'][np.array(donors)[ix],1])*signs
            dense=ld(logs[f'L{L}_dense_same_era'])-base
            sparse=ld(logs[f'L{L}_all_sae_same_era'])-base
            entry[ph]={'clean':c,'reconstructed':r,'mean_ablated':m,'accuracy_drop_pp':100*(c['accuracy']-r['accuracy']),'CE_recovery':(m['CE']-r['CE'])/denom if denom>1e-6 else None,'CE_denominator':denom,'clean_counterfactual_LD_gap':float((counter-base).mean()),'dense_same_era_delta_LD':float(dense.mean()),'all_sae_same_era_delta_LD':float(sparse.mean()),'patch_difference_mean_abs':float(np.abs(sparse-dense).mean())}
        result['layers'][str(L)]={'zero_write_max_abs':float(np.max(np.abs(logs[f'L{L}_zero_write']-logs['clean']))),'metrics':entry}
    dump(out/'report.json',result);print('QUALITY_COMPLETE',flush=True)
if __name__=='__main__':main()
