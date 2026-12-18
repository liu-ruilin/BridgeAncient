import json


def grams(t):
    t=''.join(c for c in t if c.isalnum())
    return {t[i:i+2] for i in range(len(t)-1)}


def write_rows(p,rows):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp')
    with tmp.open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    tmp.replace(p)

