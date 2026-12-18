import argparse

import numpy as np

from shared.common import WORK, dump, jsonl
from shared.models import EXTENSION_LAYERS, answer_token_ids, encode_offsets, load_tokenizer, prompt_for
from interventions.run_l14 import DATA
from shared.anchors import token_at

EXTENSIONS = tuple(EXTENSION_LAYERS)


def input_rows(model, split):
    records = {r["record_id"]: r for r in jsonl(DATA / split / "records.jsonl")}
    variants = list(jsonl(DATA / split / "variants.jsonl"))
    assert len(variants) == len(records)*8
    tok = load_tokenizer(model)
    tok.pad_token = tok.eos_token
    labelids = answer_token_ids(tok)
    items = []
    for v in variants:
        rid = v["record_id"]
        rec = records[rid]
        evidence = v["focal_evidence"]
        text = v["text"]
        for span in evidence:
            assert text[span["start"]:span["end"]] == span["text"]
        state = int(v["state"])
        right = max(span["end"] for span in evidence)
        for order in (0, 1):
            options = rec["focal_options"]
            content = (f"文本：{text}\n问题：{rec['focal_question']}\n"
                       f"A. {options[str(order)]}\nB. {options[str(1-order)]}\n请只回答 A 或 B。")
            prompt = prompt_for(tok, model, content)
            enc = encode_offsets(tok, prompt)
            offsets = enc["offset_mapping"]
            start = prompt.index(content) + len("文本：")
            focus = token_at(offsets, start + right - 1)
            end = token_at(offsets, start + len(text) - 1)
            ids = enc["input_ids"]
            assert enc["offset_mapping"][end][1] <= start + len(text)+1
            if order == 0:
                for answer, label in zip("AB", labelids):
                    assert tok.encode(prompt+answer, add_special_tokens=False) == ids + [label]
            items.append({"rid": rid, "vid": v["variant_id"], "era": v["side"],
                          "state": state, "form": v["form"], "order": order,
                          "class": rec["focal_factor"], "subtype": rec["subtype"],
                          "cluster": rec["split_cluster_id"], "ids": ids, "pos": end, "focus_pos": focus,
                          "distinct_sites": focus != end})
    items.sort(key=lambda x: (len(x["ids"]), x["vid"], x["order"]))
    index = {(r["rid"], r["era"], r["state"], r["form"], r["order"]): i for i, r in enumerate(items)}
    assert len(items) == len(index) == 16*len(records)
    donors = np.array([index[r["rid"], r["era"], 1-r["state"], r["form"], r["order"]] for r in items])
    assert np.array_equal(donors[donors], np.arange(len(donors)))
    for r in items:
        peer = items[index[r["rid"], r["era"], r["state"], r["form"], 1-r["order"]]]
        assert r["pos"] == peer["pos"] and r["focus_pos"] == peer["focus_pos"]
        assert r["ids"][:r["pos"]+1] == peer["ids"][:peer["pos"]+1]
    return tok, items, donors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=EXTENSIONS)
    args = ap.parse_args()
    out = WORK / "outputs/extensions/preflight"
    stats = {}
    for split in ("discovery", "dev", "test"):
        tok, items, _ = input_rows(args.model, split)
        stats[split] = {
            "readouts": len(items), "parents": len({r["rid"] for r in items}),
            "answer_token_ids": answer_token_ids(tok),
            "coincident_anchors": sum(not x["distinct_sites"] for x in items),
            "longest_input": max(len(r["ids"]) for r in items),
        }
        print("EXTENSION_PREFLIGHT_OK", args.model, split, stats[split], flush=True)
    dump(out / f"{args.model}.json", stats)


if __name__ == "__main__":
    main()
