from shared.common import *
import argparse,torch,numpy as np,time,math
from transformers import AutoTokenizer,AutoModelForCausalLM
from sae_training.topk_ln import TopKSAE
PHENS=['negation_scope','quantification','temporal_aspect','causal_conditional','adversative_concessive']
def pack(batch,tok):
    bs=len(batch);ml=max(len(x['ids']) for x in batch)
    ids=torch.full((bs,ml),tok.pad_token_id,device='cuda',dtype=torch.long);mask=torch.zeros_like(ids)
    for i,x in enumerate(batch):ids[i,:len(x['ids'])]=torch.tensor(x['ids'],device='cuda');mask[i,:len(x['ids'])]=1
    return ids,mask,torch.arange(bs,device='cuda'),torch.tensor([x['pos'] for x in batch],device='cuda')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--dataset',required=True);ap.add_argument('--run-id',required=True);ap.add_argument('--batch',type=int,default=4);ap.add_argument('--forward-batch',type=int,default=4);ap.add_argument('--limit-parents',type=int,default=0);a=ap.parse_args()
    assert a.forward_batch==a.batch,'Exact zero-delta replay requires same forward/gradient batch partition'
    seed();torch.set_num_threads(6);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dataset=safe(ROOT / a.dataset);out=safe(WORK/'outputs'/('discovery_'+a.run_id+'_'+a.model));out.mkdir(parents=True,exist_ok=True)
    if (out/'completed.json').exists():raise RuntimeError('Completed localization exists; refusing overwrite')
    records=list(jsonl(dataset/'discovery/records.jsonl'))
    if a.limit_parents:
        chosen=[];groups={ph:[r for r in records if r['focal_factor']==ph] for ph in PHENS}
        for i in range(max(map(len,groups.values()))):
            for g in groups.values():
                if i<len(g):chosen.append(g[i])
        records=chosen[:a.limit_parents]
    records={r['record_id']:r for r in records}
    tok=AutoTokenizer.from_pretrained(str(MODEL_ROOT / a.model),local_files_only=True);tok.pad_token=tok.eos_token
    items=[]
    for v in jsonl(dataset/'discovery/variants.jsonl'):
        if v['record_id'] not in records:continue
        suf=v['variant_id'].rsplit(':',1)[-1]
        if suf not in ['C0','C1','C0p','C1p','M0','M1','M0p','M1p','C0A','C1A','C0B','C1B','M0A','M1A','M0B','M1B']:continue
        r=records[v['record_id']]
        for order in (0,1):
            content=f"文本：{v['text']}\n问题：{r['focal_question']}\nA. {r['focal_options'][str(order)]}\nB. {r['focal_options'][str(1-order)]}\n请只回答 A 或 B。"
            prompt=content+'\n答案：' if a.model.endswith('-Base') else tok.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            enc=tok(prompt,add_special_tokens=False,return_offsets_mapping=True);end=prompt.index('文本：')+3+len(v['text'])-1
            pos=[i for i,(u,b) in enumerate(enc['offset_mapping']) if u<=end<b][-1]
            assert enc['offset_mapping'][pos][1]<=prompt.index('问题：')
            items.append({'rid':r['record_id'],'vid':v['variant_id'],'era':v['side'],'state':int(v['state']),'form':'B' if suf.endswith(('p','B')) else 'A','order':order,'class':r['focal_factor'],'cluster':r['split_cluster_id'],'ids':enc['input_ids'],'pos':pos})
    items.sort(key=lambda x:(len(x['ids']),x['vid'],x['order']))
    idx={(x['rid'],x['era'],x['state'],x['form'],x['order']):i for i,x in enumerate(items)}
    assert len(items)==16*len(records) and len(idx)==len(items)
    donors=np.array([idx[(x['rid'],x['era'],1-x['state'],x['form'],x['order'])] for x in items])
    for x in items:
        y=items[idx[(x['rid'],x['era'],x['state'],x['form'],1-x['order'])]]
        assert x['ids'][:x['pos']+1]==y['ids'][:y['pos']+1]
    checkpoint=WORK/'sae'/(a.model+'-tokenln-k128')/'layer_14.pt'
    signature={'model':a.model,'dataset_records_sha256':sha(dataset/'discovery/records.jsonl'),'dataset_variants_sha256':sha(dataset/'discovery/variants.jsonl'),'sae_sha256':sha(checkpoint),'source_code_sha256':sha(Path(__file__)),'parents':len(records),'readouts':len(items),'seed':42,'layer':14,'precision':'FP32 TF32 off','scope':'discovery_subset' if a.limit_parents else 'frozen_discovery_selection','selection':'absolute signed mean source-era attribution, no target-era/Test outcomes','batch':a.batch}
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==signature,'Resume signature mismatch'
    else:dump(out/'config.json',signature)
    dump(out/'items.json',items)
    model=AutoModelForCausalLM.from_pretrained(str(MODEL_ROOT / a.model),local_files_only=True,torch_dtype=torch.float32,device_map='cuda',attn_implementation='sdpa').eval()
    model.requires_grad_(False);model.config.use_cache=False
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False);sae=TopKSAE(k=ck['config']['k']).cuda();sae.load_state_dict(ck['state']);sae.eval();sae.requires_grad_(False)
    head=model.get_output_embeddings();labels=[tok.encode(z,add_special_tokens=False) for z in 'AB'];assert all(len(z)==1 for z in labels)
    labelids=torch.tensor([z[0] for z in labels],device='cuda')
    def project(h,mask,bi):return torch.nn.functional.linear(h[bi,mask.sum(1)-1],head.weight[labelids],head.bias[labelids] if getattr(head,'bias',None) is not None else None)
    anchorfile=out/'anchor_hidden.npy';cleanfile=out/'clean_logits.npy'
    if anchorfile.exists() and cleanfile.exists():
        hidden=torch.from_numpy(np.load(anchorfile));clean=np.load(cleanfile);print('ANCHORS_RESUMED',flush=True)
    else:
        hidden=torch.empty(len(items),4096);clean=np.zeros((len(items),2),dtype=np.float32)
        for st in range(0,len(items),a.forward_batch):
            batch=items[st:st+a.forward_batch];ids,mask,bi,pos=pack(batch,tok)
            def capture(m,aa,o):
                h=o[0] if isinstance(o,tuple) else o;hidden[st:st+len(batch)]=h[bi,pos].detach().float().cpu()
            hook=model.model.layers[13].register_forward_hook(capture)
            try:
                with torch.no_grad():h=model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state;clean[st:st+len(batch)]=project(h,mask,bi).cpu().numpy()
            finally:hook.remove()
            if st%(a.forward_batch*32)==0:print('ANCHORS',st,len(items),flush=True)
        np.save(anchorfile,hidden.numpy());np.save(cleanfile,clean);print('ANCHORS_COMPLETE',flush=True)
    keys=[(e,ph) for e in 'CM' for ph in PHENS];ki={k:i for i,k in enumerate(keys)}
    statefile=out/'attribution_state.pt'
    if statefile.exists():state=torch.load(statefile,map_location='cpu',weights_only=False);start=state['next']
    else:state={'next':0,'sum':np.zeros((10,16384),np.float64),'fires':np.zeros((10,16384),np.float64),'sq':np.zeros((10,16384),np.float64),'n':np.zeros(10,np.int64),'checks':{}};start=0
    for st in range(start,len(items),a.batch):
        batch=items[st:st+a.batch];bs=len(batch);ids,mask,bi,pos=pack(batch,tok)
        with torch.no_grad():zr=sae.encode(hidden[st:st+bs].cuda());zd=sae.encode(hidden[donors[st:st+bs]].cuda())
        z=zr.detach().requires_grad_(True)
        def intervention(m,aa,o):
            h=o[0] if isinstance(o,tuple) else o
            h=h.detach().clone();h[bi,pos]=h[bi,pos]+(z-zr)@sae.decoder
            return (h,)+o[1:] if isinstance(o,tuple) else h
        hook=model.model.layers[13].register_forward_hook(intervention)
        signs=torch.tensor([1. if answer_index(items[donors[st+j]])==0 else -1. for j in range(bs)],device='cuda')
        try:
            h=model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state;logits=project(h,mask,bi)
            objective=((logits[:,0]-logits[:,1])*signs).sum()
            grad,=torch.autograd.grad(objective,z)
        finally:hook.remove()
        replay=float(np.abs(logits.detach().cpu().numpy()-clean[st:st+bs]).max());assert replay<1e-4,('zero-delta replay mismatch',replay)
        state['checks']['max_zero_delta_replay_error']=max(replay,state['checks'].get('max_zero_delta_replay_error',0.))
        if st==0 and 'finite_difference' not in state['checks']:
            feature=int(grad[0].abs().argmax());eps=.1
            fd=[]
            for sign in [-1.,1.]:
                perturb=torch.zeros_like(zr);perturb[0,feature]=sign*eps
                def finite_hook(m,aa,o):
                    hh=o[0] if isinstance(o,tuple) else o;hh=hh.clone();hh[bi,pos]=hh[bi,pos]+perturb@sae.decoder
                    return (hh,)+o[1:] if isinstance(o,tuple) else hh
                hk=model.model.layers[13].register_forward_hook(finite_hook)
                try:
                    with torch.no_grad():hh=model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state;lg=project(hh,mask,bi);fd.append(float((lg[0,0]-lg[0,1])*signs[0]))
                finally:hk.remove()
            numerical=(fd[1]-fd[0])/(2*eps);analytic=float(grad[0,feature]);err=abs(numerical-analytic)
            assert err<max(.001,.05*abs(analytic)),('gradient finite difference failure',analytic,numerical)
            state['checks']['finite_difference']={'feature':feature,'epsilon':eps,'analytic':analytic,'numerical':numerical,'abs_error':err}
            print('GRADIENT_CHECK',state['checks']['finite_difference'],flush=True)
        attr=((zd-zr)*grad).detach().cpu().numpy();freq=(zr>0).cpu().numpy();sq=zr.square().cpu().numpy()
        for i,x in enumerate(batch):
            k=ki[(x['era'],x['class'])];state['sum'][k]+=attr[i];state['fires'][k]+=freq[i];state['sq'][k]+=sq[i];state['n'][k]+=1
        state['next']=st+bs
        if st%(a.batch*32)==0 or state['next']==len(items):
            tmp=statefile.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(statefile)
            print('ATTRIBUTION',state['next'],len(items),'gpu_GB',torch.cuda.memory_allocated()/1e9,flush=True)
        del h,logits,objective,grad,z,zr,zd
    selection={};rng=np.random.default_rng(42)
    for k,(era,ph) in enumerate(keys):
        assert state['n'][k]>0
        mean=state['sum'][k]/state['n'][k];freq=state['fires'][k]/state['n'][k];rms=np.sqrt(state['sq'][k]/state['n'][k])
        active=np.flatnonzero(freq>0);rank=active[np.argsort(-np.abs(mean[active]),kind='stable')]
        assert len(rank)>=256,'Too few active features for disjoint top128/random128'
        G=rank[:128];cov=np.stack([np.log(freq[active]),np.log(np.maximum(rms[active],1e-12))],1);mu=cov.mean(0);sd=np.maximum(cov.std(0),1e-8)
        features=(np.stack([np.log(np.maximum(freq,1e-12)),np.log(np.maximum(rms,1e-12))],1)-mu)/sd
        selections={}
        for budget in [8,32,128]:
            chosen=G[:budget];randoms=[]
            for rep in range(3):
                used=set(map(int,G));ids=[]
                for j in chosen:
                    pool=np.array([u for u in active if int(u) not in used])
                    dist=((features[pool]-features[j])**2).sum(1)
                    nearest=pool[np.argsort(dist,kind='stable')[:32]];u=int(rng.choice(nearest));ids.append(u);used.add(u)
                assert ids not in randoms;randoms.append(ids)
            selections[str(budget)]={'features':chosen.tolist(),'signed_mean_attribution':mean[chosen].tolist(),'random_sets':randoms,'matching':'uniform among 32 nearest remaining active features in standardized log-frequency/log-RMS; excludes top128','selected_frequency':freq[chosen].tolist(),'selected_RMS':rms[chosen].tolist(),'random_frequency':[[float(freq[j]) for j in ss] for ss in randoms],'random_RMS':[[float(rms[j]) for j in ss] for ss in randoms]}
        selection[era+':'+ph]={'readouts':int(state['n'][k]),'active_features':len(active),'budgets':selections}
    dump(out/'selected_features.json',selection);np.savez(out/'attribution_statistics.npz',sum=state['sum'],fires=state['fires'],sq=state['sq'],n=state['n'])
    dump(out/'completed.json',{**signature,'checks':state['checks'],'feature_selection_complete':True,'cross_era_interventions_complete':False})
    print('DISCOVERY_COMPLETE',flush=True)
if __name__=='__main__':main()
