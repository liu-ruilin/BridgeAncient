from shared.common import *
import argparse,time,math,numpy as np,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from sae_training.topk_ln import TopKSAE

class ActivationStream:
    def __init__(self,model,tag,layers,eval_mode=False):
        self.model=model;self.layers=layers;self.cap={};self.handles=[]
        self.cursors=[0,0];self.pending=[None,None];self.raw_rows=[0,0]
        for L in layers:
            def hook(m,a,o,L=L):self.cap[L]=(o[0] if isinstance(o,tuple) else o).detach()
            self.handles.append(model.model.layers[L-1].register_forward_hook(hook))
        self.ds=[]
        for sd,era in enumerate(['ancient','modern']):
            d=ROOT / "SAE-T" / "corpus";z=np.load(d/f'{era}_index.npz')
            ix=np.flatnonzero(z['is_eval'] if eval_mode else ~z['is_eval'])
            np.random.default_rng(42+sd).shuffle(ix)

            ix=np.concatenate([a[np.argsort(np.diff(z['offset'])[a],kind='stable')] for a in np.array_split(ix,max(1,len(ix)//1024))])
            self.ds.append((np.load(d/f'{era}_ids.npy',mmap_mode='r'),z['offset'],ix))
    def close(self):
        for h in self.handles:h.remove()
    @torch.no_grad()
    def collect(self,sd,n):
        cur=self.pending[sd]
        got=0 if cur is None else len(cur[self.layers[0]])
        pieces=[] if cur is None else [cur]
        ids,off,order=self.ds[sd]
        while got<n:
            st=self.cursors[sd]
            if st>=len(order):break

            chosen=[];ml=0
            for j in order[st:st+32]:
                length=int(off[j+1]-off[j])
                if chosen and max(ml,length)*(len(chosen)+1)>4096:break
                chosen.append(int(j));ml=max(ml,length)
            self.cursors[sd]+=len(chosen)
            x=torch.zeros((len(chosen),ml),dtype=torch.long,device='cuda')
            mask=torch.zeros_like(x)
            for i,j in enumerate(chosen):
                seq=np.asarray(ids[off[j]:off[j+1]]).copy()
                x[i,:len(seq)]=torch.from_numpy(seq).to('cuda');mask[i,:len(seq)]=1
            self.model.model(input_ids=x,attention_mask=mask,use_cache=False)
            select=mask.bool()
            part={L:self.cap.pop(L)[select].to(torch.bfloat16) for L in self.layers}
            got+=len(part[self.layers[0]]);pieces.append(part)
        if not pieces:raise StopIteration
        merged={L:torch.cat([p[L] for p in pieces]) for L in self.layers}
        n=min(n,got)
        out={L:a[:n] for L,a in merged.items()}
        self.pending[sd]={L:a[n:].clone() for L,a in merged.items()}
        self.raw_rows[sd]+=n
        return out

def evaluate(sae,x):
    sae.eval()
    with torch.no_grad():
        sq=0.;cnt=torch.zeros(sae.width,device='cuda');l0=0
        mean=x.float().mean(0);var=(x.float()-mean).square().sum().item()
        per=[]
        for xb in x.split(256):
            z=sae.encode(xb.float());rec=sae(xb.float())
            err=(rec-xb.float()).square().sum(-1)
            per.append(1-err/(xb.float()-mean).square().sum(-1).clamp_min(1e-12))
            sq+=err.sum().item();cnt+=(z>0).sum(0);l0+=(z>0).sum().item()
        return {'n':len(x),'EV':1-sq/max(var,1e-12),'median_EV':torch.cat(per).median().item(),'MSE':sq/x.numel(),'L0':l0/len(x),'dead_fraction':(cnt==0).float().mean().item()}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True,choices=['Qwen3-8B','Qwen3-8B-Base'])
    ap.add_argument('--tokens',type=int,default=10_002_432);ap.add_argument('--batch',type=int,default=4096)
    ap.add_argument('--run-tag',default='');ap.add_argument('--layers',default='7,14,27');ap.add_argument('--k',type=int,default=64)
    args=ap.parse_args();seed();torch.set_num_threads(8)
    assert torch.cuda.is_available()
    layers=list(map(int,args.layers.split(',')));out=WORK/'sae'/(args.model+args.run_tag);out.mkdir(parents=True, exist_ok=True)
    latest=out/'latest.pt'
    assert not (out/'completed.json').exists(),'Completed run exists: refusing overwrite'
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=AutoModelForCausalLM.from_pretrained(str(MODEL_ROOT / args.model),local_files_only=True,torch_dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa').eval()
    model.requires_grad_(False);model.config.use_cache=False


    cap={}
    handle=model.model.layers[max(layers)-1].register_forward_hook(
        lambda m,i,o:cap.update(h=(o[0] if isinstance(o,tuple) else o).detach().clone()))
    probe=torch.from_numpy(np.load(ROOT / "SAE-T" / "corpus/ancient_ids.npy",mmap_mode='r')[:32].copy()).long().unsqueeze(0).cuda()
    with torch.no_grad():model.model(input_ids=probe,use_cache=False)
    full=cap.pop('h')
    old_layers=model.model.layers
    model.model.layers=torch.nn.ModuleList(list(old_layers)[:max(layers)])
    with torch.no_grad():model.model(input_ids=probe,use_cache=False)
    assert torch.equal(full,cap.pop('h')),'Prefix truncation changed extraction'
    handle.remove();del old_layers,full,probe,cap
    torch.cuda.empty_cache()
    print('PREFIX_EQUIVALENCE_PASSED',max(layers),flush=True)
    stream=ActivationStream(model,args.model,layers)
    saes={L:TopKSAE(k=args.k).cuda() for L in layers}
    opts={L:torch.optim.Adam(s.parameters(),lr=2e-4,betas=(.9,.999),eps=1e-8) for L,s in saes.items()}
    steps=math.ceil(args.tokens/args.batch);start=0;time0=time.time()
    cfg={'extraction_prefix_layers':max(layers),'normalization':'per_token_LN','patch_coefficients':'de_normalized_by_token_std','model':args.model,'seed':42,'layers':layers,'width':16384,'k':args.k,'batch':args.batch,'gradient_accumulation_steps':1,'budget_tokens':steps*args.batch,'per_model_separate_dictionary':True,'era_balance':'exact 1:1 every batch','dtype':'bf16 matrix multiplications, FP32 parameters/Adam','corpus_manifest_sha256':sha(ROOT / "SAE-T" / "corpus/manifest.json"),'source_code_sha256':sha(Path(__file__)),'status':'training'}
    dump(out/'config.json',cfg)
    if latest.exists():
        ck=torch.load(latest,map_location='cpu',weights_only=False)
        assert ck['config']['k']==args.k and ck['config']['corpus_manifest_sha256']==cfg['corpus_manifest_sha256']
        for L in layers:saes[L].load_state_dict(ck['saes'][L]);opts[L].load_state_dict(ck['optimizers'][L])
        start=ck['step'];stream.cursors=ck['cursors'];stream.raw_rows=ck['raw_rows']
        stream.pending=[None if p is None else {L:x.cuda() for L,x in p.items()} for p in ck['pending']]
        torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
    if start==0:
        ca=stream.collect(0,8192);cb=stream.collect(1,8192)
        for L,s in saes.items():s.initialize(torch.cat([ca[L],cb[L]]))
        for sd,c in enumerate([ca,cb]):
            stream.pending[sd]={L:torch.cat([c[L],stream.pending[sd][L]]) for L in layers}
        stream.raw_rows=[0,0]
    def save(step):
        ck={'config':cfg,'step':step,'saes':{L:s.state_dict() for L,s in saes.items()},'optimizers':{L:o.state_dict() for L,o in opts.items()},'cursors':stream.cursors,'raw_rows':stream.raw_rows,'pending':stream.pending,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()}
        tmp=out/'latest.tmp';torch.save(ck,tmp);tmp.replace(latest)
    log=(WORK/'logs'/f'train_{args.model}{args.run_tag}.jsonl').open('a')
    for st in range(start,steps):
        a=stream.collect(0,args.batch//2);b=stream.collect(1,args.batch//2)
        if len(a[layers[0]])!=args.batch//2 or len(b[layers[0]])!=args.batch//2:raise RuntimeError('Insufficient unique tokens: refusing repeat or era imbalance')
        order=torch.randperm(args.batch,device='cuda')
        vals={}
        for L in layers:
            x=torch.cat([a[L],b[L]])[order]
            s=saes[L]
            s.train();o=opts[L];o.zero_grad(set_to_none=True)
            lr=2e-4*min(1.,(st+1)/50)*(.1+.9*.5*(1+math.cos(math.pi*st/max(1,steps-1))))
            for g in o.param_groups:g['lr']=lr
            with torch.autocast('cuda',dtype=torch.bfloat16):loss,met=s.loss(x.float())
            if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss at {st} L{L}')
            loss.backward();s.project_grad();torch.nn.utils.clip_grad_norm_(s.parameters(),1.)
            o.step();s.normalize();vals[str(L)]=met
        if (st+1)%10==0 or st==start:
            rec={'step':st+1,'total_steps':steps,'tokens_per_era':stream.raw_rows,'elapsed_seconds':time.time()-time0,'metrics':vals,'GPU_alloc_GB':torch.cuda.memory_allocated()/1e9}
            log.write(json.dumps(rec)+'\n');log.flush();print(json.dumps(rec),flush=True)
        if (st+1)%250==0:save(st+1)
    save(steps);stream.close();log.close()
    val=ActivationStream(model,args.model,layers,True)
    a=val.collect(0,8192);b=val.collect(1,8192);val.close()
    quality={}
    for L,s in saes.items():
        quality[str(L)]={era:evaluate(s,v[L]) for era,v in [('ancient',a),('modern',b)]}
        p=out/f'layer_{L:02d}.pt';tmp=p.with_suffix('.tmp')
        torch.save({'config':cfg,'layer':L,'state':s.state_dict(),'quality':quality[str(L)]},tmp);tmp.replace(p)
    cfg['status']='training_complete_functional_validation_pending'
    dump(out/'reconstruction_quality.json',quality)
    dump(out/'completed.json',dict(cfg,steps=steps,unique_token_positions_per_era=stream.raw_rows,epochs=1,seconds=time.time()-time0))
    print('TRAINING_COMPLETE',json.dumps(quality),flush=True)
if __name__=='__main__':main()
