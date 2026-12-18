from pathlib import Path
import os,json,hashlib,random
ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = Path(os.environ.get("BRIDGEANCIENT_MODEL_ROOT", ROOT / "models"))
WORK=ROOT/'Feature Intervention'
for key in ('HF_HOME','TRANSFORMERS_CACHE','HF_DATASETS_CACHE','TORCH_HOME','XDG_CACHE_HOME','TRITON_CACHE_DIR','TMPDIR'):
    p=WORK/'cache'/key.lower();p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
def safe(p):
    p=Path(p).resolve()
    if not p.is_relative_to(ROOT):raise ValueError(f'Outside experiment root: {p}')
    return p
def dump(p,obj):
    p=safe(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with safe(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def seed():
    import numpy as np,torch
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
def jsonl(p):
    with safe(p).open() as f:
        for s in f:
            if s.strip():yield json.loads(s)


def dataset_sha256(path):
    files = [f"{split}/{kind}.jsonl" for split in ("discovery", "dev", "test")
             for kind in ("records", "variants", "readouts")]
    files.extend(("form_assignments.jsonl", "phenomena.json"))
    digest = hashlib.sha256()
    for name in files:
        digest.update(f"{name}\t{sha(path / name)}\n".encode("utf-8"))
    return digest.hexdigest()


def answer_index(item):
    return int(int(item["state"]) != int(item["order"]))
