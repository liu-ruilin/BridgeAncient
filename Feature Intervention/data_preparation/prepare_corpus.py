from shared.common import *
import numpy as np,re
from transformers import AutoTokenizer
def norm(s):return ''.join(c for c in s if c.isalnum())
def main():
    tok=AutoTokenizer.from_pretrained(str(MODEL_ROOT / "Qwen3-8B"),local_files_only=True)
    tok2=AutoTokenizer.from_pretrained(str(MODEL_ROOT / "Qwen3-8B-Base"),local_files_only=True)
    assert tok.get_vocab()==tok2.get_vocab(),'Tokenizer mismatch'

    protected=set();short=set()
    reference = Path(os.environ.get("BRIDGEANCIENT_LEAKAGE_REFERENCE", ROOT / "data"))
    splits = ("discovery", "dev", "test")
    for split in splits:
        p = reference / split / "variants.jsonl"
        for v in map(json.loads, p.read_text(encoding="utf-8").splitlines()):
            if v['variant_id'].rsplit(':', 1)[-1] not in {'C0A','C0B','C1A','C1B','M0A','M0B','M1A','M1B','C0','C1','C0p','C1p','M0','M1','M0p','M1p'}:continue
            s=norm(v['text'])
            if len(s)>=17:protected.update(s[i:i+17] for i in range(len(s)-16))
            elif s:short.add(s)
    corpora=[[s.rstrip('\n') for s in (ROOT/'SAE-T'/f'corpus_{era}.txt').open()] for era in ['ancient','modern']]
    assert len(corpora[0])==len(corpora[1])


    n=len(corpora[0]);parent=list(range(n));first={}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    normalized=[[norm(s) for s in ss] for ss in corpora]
    for ss in normalized:
        for i,s in enumerate(ss):
            if not s:continue
            if s in first:parent[find(i)]=find(first[s])
            else:first[s]=i
    banned=set();reasons=[]
    for sd,ss in enumerate(normalized):
        for i,s in enumerate(ss):
            hit=s in short or any(s[j:j+17] in protected for j in range(max(0,len(s)-16)))
            if hit:
                banned.add(find(i));reasons.append({'side':sd,'line':i,'reason':'current_benchmark_overlap'})
    out=ROOT / "SAE-T" / "corpus";out.mkdir(exist_ok=True)
    stat={'seed':42,'original_lines_per_era':n,'excluded_pairs':0,'overlap_lines':len(reasons),'tokenizer':'local Qwen3 shared vocabulary','holdout':'paired and normalized-duplicate connected components, deterministic 2%','sequence_policy':'no token deletion; sequences longer than 1024 tokens split into consecutive windows; context reset at window boundaries'}

    excluded={i for i in range(n) if find(i) in banned}
    stat['excluded_pairs']=len(excluded);dump(out/'overlap_audit.json',reasons)
    for sd,era in enumerate(['ancient','modern']):
        ids=[];offset=[0];lines=[];ev=[];longs=0
        for b in range(0,n,2048):
            idx=[i for i in range(b,min(n,b+2048)) if i not in excluded and normalized[sd][i]]
            enc=tok([corpora[sd][i] for i in idx],add_special_tokens=False)['input_ids']
            for i,ts in zip(idx,enc):
                isev=int(hashlib.sha256(f'42:{find(i)}'.encode()).hexdigest()[:8],16)%50==0
                if len(ts)>1024:longs+=1
                for st in range(0,len(ts),1024):
                    part=ts[st:st+1024]
                    ids.extend(part);offset.append(len(ids));lines.append(i);ev.append(isev)
        np.save(out/f'{era}_ids.npy',np.array(ids,dtype=np.int32))
        np.savez(out/f'{era}_index.npz',offset=np.array(offset,dtype=np.int64),line=np.array(lines,dtype=np.int32),is_eval=np.array(ev,dtype=bool))
        lens=np.diff(offset);ev=np.array(ev,dtype=bool)
        stat[era]={'sequences':len(lines),'tokens':len(ids),'train_tokens':int(lens[~ev].sum()),'eval_tokens':int(lens[ev].sum()),'long_lines_split':longs,'source_sha256':sha(ROOT/'SAE-T'/f'corpus_{era}.txt')}
        print(era,stat[era],flush=True)
    dump(out/'manifest.json',stat)
if __name__=='__main__':main()
