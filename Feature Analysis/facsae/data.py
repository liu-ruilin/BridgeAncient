import json
import os

import numpy as np

from . import config as C


def load_records(split):
    out = {}
    with open(C.DATA / split / "records.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out[d["record_id"]] = d
    return out


def load_benchmark_texts():


    items = []
    for split in C.SPLITS:
        recs = load_records(split)
        with open(C.DATA / split / "variants.jsonl", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                side, state = d["side"], int(d["state"])
                form = {"A": "o", "B": "p"}[d["form"]]
                rec = recs[d["record_id"]]
                items.append({
                    "idx": len(items),
                    "split": split,
                    "record_id": d["record_id"],
                    "phenomenon": rec["focal_factor"],
                    "phenomenon_code": C.PHENOMENA[rec["focal_factor"]][0],
                    "side": side,
                    "state": state,
                    "form": form,
                    "variant_id": d["variant_id"],
                    "text": d["text"],
                    "evidence": [{"start": int(e["start"]), "end": int(e["end"]),
                                  "text": e["text"]} for e in d["focal_evidence"]],
                })
    items.sort(key=lambda r: (C.SPLITS.index(r["split"]), r["record_id"], r["side"],
                              r["state"], r["form"]))
    for i, it in enumerate(items):
        it["idx"] = i
    return items


def variant_key(item):
    return (item["record_id"], item["side"], item["state"], item["form"])


def build_prompt(tokenizer, text, instruct):

    if not instruct:
        return text, 0
    msgs = [{"role": "user", "content": text}]
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=False)
    s = prompt.find(text)
    if s < 0:
        raise ValueError(f"user text not found verbatim in chat template: {text!r}")
    return prompt, s


def map_text_to_tokens(tokenizer, text, evidence, instruct=False):


    prompt, off = build_prompt(tokenizer, text, instruct)
    enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    lo, hi = off, off + len(text)

    text_positions = [p for p, (s, e) in enumerate(offs)
                      if s >= lo and e <= hi and e > s]
    if not text_positions:
        raise ValueError(f"no text tokens for {text!r}")


    alone = tokenizer(text, add_special_tokens=False)["input_ids"]
    align_ok = len(alone) == len(text_positions)

    ev_pos, unmapped = set(), 0
    for ev in evidence:
        a, b = lo + ev["start"], lo + ev["end"]
        hit = [p for p, (s, e) in enumerate(offs) if e > s and s < b and e > a]
        if not hit:
            unmapped += 1
        ev_pos.update(hit)
    ev_pos = sorted(ev_pos)
    return {
        "input_ids": ids,
        "text_positions": text_positions,
        "last_text_pos": text_positions[-1],
        "evidence_pos": ev_pos,
        "n_text_tokens": len(text_positions),
        "align_ok": bool(align_ok),
        "unmapped_evidence": unmapped,
    }


def char_to_token(offsets, chars):


    chars = np.asarray(chars, dtype=np.int64)
    valid_pos = np.array([p for p, (s, e) in enumerate(offsets) if e > s], dtype=np.int64)
    out = np.full(chars.shape, -1, dtype=np.int64)
    if valid_pos.size == 0 or chars.size == 0:
        return out, out >= 0
    starts = np.array([offsets[p][0] for p in valid_pos], dtype=np.int64)
    ends = np.array([offsets[p][1] for p in valid_pos], dtype=np.int64)
    loc = np.searchsorted(starts, chars, side="right") - 1
    ok = (loc >= 0) & (loc < starts.size)
    loc_c = np.clip(loc, 0, starts.size - 1)
    ok &= (chars >= starts[loc_c]) & (chars < ends[loc_c])
    out[ok] = valid_pos[loc_c[ok]]
    return out, ok


def load_positions():
    sides, lines, chars, weights = [], [], [], []
    with open(C.SAE_T / "positions.jsonl", encoding="utf-8") as f:
        for raw in f:
            d = json.loads(raw)
            sides.append(0 if d["side"] == "ancient" else 1)
            lines.append(int(d["line"]))
            chars.append(int(d["char"]))
            weights.append(float(d["weight"]))
    return (np.asarray(sides, dtype=np.int8), np.asarray(lines, dtype=np.int64),
            np.asarray(chars, dtype=np.int64), np.asarray(weights, dtype=np.float32))


def sample_positions(n_total, seed=C.SEED):


    path = C.ACT_DIR / "positions_sample.npz"
    if path.exists():
        try:
            z = np.load(path)
            ok = (int(z["n_total"]) == n_total
                  and int(z["line"].shape[0]) == n_total
                  and int(z["is_eval"].shape[0]) == n_total)
        except Exception:
            ok = False
        if ok:
            return {k: z[k] for k in z.files}
    side, line, char, weight = load_positions()
    rng = np.random.default_rng(seed)
    n = min(n_total, len(line))
    idx = rng.choice(len(line), size=n, replace=False)
    idx.sort()
    side, line, char, weight = side[idx], line[idx], char[idx], weight[idx]
    is_eval = rng.random(n) < C.EVAL_FRAC
    out = {"n_total": np.array(n), "side": side, "line": line, "char": char,
           "weight": weight, "is_eval": is_eval}
    path.parent.mkdir(parents=True, exist_ok=True)


    tmp = path.with_suffix(f".tmp{os.getpid()}.npz")
    np.savez(tmp, **out)
    os.replace(tmp, path)
    return out


def load_corpus_lines():
    ancient = [l.rstrip("\n") for l in open(C.SAE_T / "corpus_ancient.txt", encoding="utf-8")]
    modern = [l.rstrip("\n") for l in open(C.SAE_T / "corpus_modern.txt", encoding="utf-8")]
    return [ancient, modern]


def iter_length_sorted_batches(lengths, token_budget=C.TOKEN_BUDGET):

    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    cur, cur_max = [], 1
    for i in order:
        L = max(1, lengths[i])
        new_max = max(cur_max, L)
        if cur and new_max * (len(cur) + 1) > token_budget:
            yield cur
            cur, cur_max = [i], L
        else:
            cur.append(i)
            cur_max = new_max
    if cur:
        yield cur


def dense_to_sparse(dense):

    ids, vals, off = [], [], [0]
    for i in range(dense.shape[0]):
        row = dense[i]
        nz = np.flatnonzero(row > 0)
        ids.append(nz.astype(np.int32))
        vals.append(row[nz].astype(np.float32))
        off.append(off[-1] + nz.size)
    ids = np.concatenate(ids) if ids else np.zeros(0, np.int32)
    vals = np.concatenate(vals) if vals else np.zeros(0, np.float32)
    return ids, vals, np.asarray(off, dtype=np.int64)
