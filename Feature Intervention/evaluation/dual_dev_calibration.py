import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from shared.common import answer_index, dataset_sha256, dump, sha
from interventions.intervene_selected_main import write_dual
from shared.models import answer_token_ids, load_model
from evaluation.preflight_extensions import input_rows
from interventions.run_l14 import DATA, MODELS, WORK, read
from shared.anchors import pack
from metrics.summarize_interventions import PHENS, direction_macro
from sae_training.topk_ln import TopKSAE

LAYERS = (7, 14, 27)
BATCH = 16
OUT = WORK / "outputs/layers/dual_dev_calibration"


def checkpoint(model, layer):
    tag = "-tokenln-k128" if layer == 14 else "-tokenln-k128-l7-l27"
    return WORK / "sae" / (model+tag) / f"layer_{layer:02d}.pt"


def npz_write(path, **data):
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **data)
    temp.replace(path)


def load_reference(name, items, reference):
    saved = read(reference / "items.json")
    lookup = {(row["vid"], row["order"]): i for i, row in enumerate(saved)}
    assert len(lookup) == len(items)
    with np.load(reference / "logits.npz") as archive:
        order = [lookup[row["vid"], row["order"]] for row in items]
        for row, i in zip(items, order):
            assert all(row[k] == saved[i][k] for k in ("rid", "state", "order", "class", "cluster", "era", "pos"))
        return {k: archive[k][order] for k in archive.files}


@torch.inference_mode()
def run(name, tok, items, donors, layers, out, suite, reference):
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    lm = load_model(name, torch.float32).requires_grad_(False)
    layers_by_number = {l:lm.model.layers[l-1] for l in layers}
    head, labelids = lm.get_output_embeddings(), answer_token_ids(tok)
    w = head.weight[labelids]
    bias = head.bias[labelids] if head.bias is not None else None

    def score(inputs, batch, last):
        x = lm.model(**inputs).last_hidden_state
        return torch.nn.functional.linear(x[batch,last], w, bias)

    if suite == "dense":
        anchors = out / "clean_and_anchors.npz"
    else:
        anchors = out.parent / "dense/clean_and_anchors.npz"
    n = len(items)
    if not anchors.exists():
        assert suite == "dense"
        clean = np.empty((n, 2), dtype=np.float32)
        vectors = {l:torch.empty((n,2,lm.config.hidden_size), dtype=torch.float32, device="cuda")
                   for l in layers}
        for start in range(0, n, BATCH):
            rows = items[start:start+BATCH]
            inputs, batch, last, sites = pack(rows, tok.eos_token_id)
            end = start + len(rows)

            def capture(layer):
                def hook(_module, _args, output):
                    h = output[0] if isinstance(output, tuple) else output
                    vectors[layer][start:end] = h[batch[:, None], sites]
                return hook
            handles = [target.register_forward_hook(capture(l)) for l,target in layers_by_number.items()]
            try:
                clean[start:end] = score(inputs, batch, last).cpu().numpy()
            finally:
                for handle in handles:
                    handle.remove()
            if start % 1024 == 0:
                print("ANCHORS", end, n, flush=True)

        np.testing.assert_allclose(clean, reference["clean"], rtol=1e-4, atol=1e-3)
        npz_write(anchors, clean=clean, **{f"L{l}":v.cpu().numpy() for l,v in vectors.items()})
    else:
        with np.load(anchors) as data:
            clean = data["clean"]
            vectors = {l:torch.from_numpy(data[f"L{l}"]).cuda() for l in layers}
        np.testing.assert_allclose(clean, reference["clean"], rtol=1e-4, atol=1e-3)
    for layer, value in vectors.items():
        assert value.shape == (n,2,lm.config.hidden_size) and torch.isfinite(value).all()

    progress = out / "readouts_progress.npz"
    effects = ("dense",) if suite == "dense" else ("all_sae", "reconstruct", "mean")
    names = [f"L{l}_{effect}" for l in layers for effect in effects]
    scores = {key:np.full((n,2),np.nan,dtype=np.float32) for key in names}
    offset = 0
    if progress.exists():
        with np.load(progress) as past:
            offset = int(past["next"])
            assert 0 <= offset <= n
            scores = {key:past[key] for key in names}
    saes = {}
    if suite == "fidelity":
        for l in layers:
            state = torch.load(checkpoint(name,l),map_location="cpu",weights_only=True)
            sae = TopKSAE(k=128).cuda().eval().requires_grad_(False)
            sae.load_state_dict(state["state"])
            saes[l] = sae

    for start in range(offset, n, BATCH):
        rows = items[start:start+BATCH]
        inputs, batch, last, sites = pack(rows, tok.eos_token_id)
        end = start + len(rows)
        for layer, target in layers_by_number.items():
            current = vectors[layer][start:end]
            source = vectors[layer][donors[start:end]]
            for effect in effects:
                if effect == "dense":
                    values, replace = source, True
                else:
                    sae = saes[layer]
                    if effect == "all_sae":
                        values, replace = (sae.encode(source)-sae.encode(current)) @ sae.decoder, False
                    elif effect == "reconstruct":
                        values, replace = sae(current), True
                    else:
                        values, replace = sae.raw_mean.expand_as(current), True

                def patch(_module, _args, output):
                    h = output[0] if isinstance(output,tuple) else output
                    if start == 0:
                        torch.testing.assert_close(h[batch[:,None],sites], current, rtol=0, atol=0)
                    h = write_dual(h, batch, sites[:,0], sites[:,1], values, replace=replace)
                    return (h,)+output[1:] if isinstance(output,tuple) else h
                handle = target.register_forward_hook(patch)
                try:
                    scores[f"L{layer}_{effect}"][start:end] = score(inputs, batch, last).cpu().numpy()
                finally:
                    handle.remove()
        if start % 512 == 0 or end == n:
            npz_write(progress,next=np.array(end),**scores)
            print(suite.upper(),name,end,n,flush=True)
    assert all(np.isfinite(s).all() for s in scores.values())
    npz_write(out/"logits.npz",clean=clean,**scores)
    return clean,scores


def report(items, donors, clean, scores):
    sign = np.array([1-2*answer_index(items[i]) for i in donors])
    margin = lambda a:(a[:,0].astype(float)-a[:,1].astype(float))*sign
    base = margin(clean)
    gap = margin(clean[donors])-base
    diffs = {k:margin(v)-base for k,v in scores.items()}
    groups = defaultdict(lambda:defaultdict(list))
    for i,row in enumerate(items):
        groups[row["era"],row["class"]][row["rid"]].append(i)
    clusters = {row["rid"]:row["cluster"] for row in items}
    results = {}
    for era in "CM":
        cells = []
        by_class = {}
        for ph in PHENS:
            records = groups[era,ph]
            block = np.array([records[rid] for rid in records])
            assert block.shape[1]==8
            g = gap[block].mean(1)
            payload = {k:np.column_stack((v[block].mean(1),g)) for k,v in diffs.items()}
            cell = {"clusters":[clusters[rid] for rid in records],"arrays":payload}
            cells.append(cell)
            by_class[ph] = direction_macro([cell])["results"]
        results[era] = {"five":direction_macro(cells)["results"],"per_class":by_class}
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",required=True,choices=MODELS)
    parser.add_argument("--suite",choices=("dense","fidelity"),default="dense")
    parser.add_argument("--layers",nargs="+",type=int,choices=LAYERS)
    parser.add_argument("--prepare-only",action="store_true")
    args = parser.parse_args()
    layers = tuple(dict.fromkeys(args.layers or (LAYERS if args.suite=="dense" else (7,27))))
    if args.suite=="dense":
        assert layers==LAYERS
    out = OUT / args.model / args.suite
    out.mkdir(parents=True,exist_ok=True)
    ref = WORK/"outputs"/f"quality_l7_l27_dev_{args.model}"
    tok,rows,donors = input_rows(args.model,"dev")
    for row in rows:
        row["focus"], row["end"] = row["focus_pos"], row["pos"]
    assert len(rows)==6432 and len({x["rid"] for x in rows})==402
    baseline=load_reference(args.model,rows,ref)
    conf={"source_sha256":sha(Path(__file__)),"dataset_sha256":dataset_sha256(DATA),
          "old_dev_logits_sha256":sha(ref/"logits.npz"),"parents":402,"readouts":6432,
          "layers":list(layers),"suite":args.suite,"model":args.model,"split":"dev",
          "anchor":"focus_and_sentence_end","donor":"same era, same parent, same form, opposite state, same choice order",
          "coincident_sites":sum(not x["distinct_sites"] for x in rows)}
    if args.suite=="fidelity":
        conf["sae_sha256"]={str(l):sha(checkpoint(args.model,l)) for l in layers}
        conf["dense_manifest_sha256"]=sha(out.parent/"dense/completed.json")
    config=out/"config.json"
    if config.exists():
        assert conf==read(config)
    else:
        dump(config,conf)
    print("DUAL_DEV_PREFLIGHT_OK",args.model,args.suite,conf["readouts"],flush=True)
    if args.prepare_only or (out/"completed.json").exists():
        return
    clean, scores = run(args.model,tok,rows,donors,layers,out,args.suite,baseline)
    if args.suite=="dense":
        singles={f"L{l}_sentence_end_dense":baseline[f"L{l}_dense_same_era"] for l in (7,27)}
        scores.update(singles)
    else:
        with np.load(out.parent/"dense/logits.npz") as dense:
            scores.update({f"L{l}_dense":dense[f"L{l}_dense"] for l in layers})
    result=report(rows,donors,clean,scores)
    if args.suite=="fidelity":
        labels=np.array([answer_index(x) for x in rows])
        ce=lambda a:np.logaddexp(a[:,0].astype(float),a[:,1].astype(float)).mean()-a[np.arange(len(a)),labels].mean(dtype=float)
        ce_clean=ce(clean)
        by_layer={}
        for l in layers:
            reconstruct=scores[f"L{l}_reconstruct"]
            mean=scores[f"L{l}_mean"]
            denom=ce(mean)-ce_clean
            recovery=(ce(mean)-ce(reconstruct))/denom if denom>1e-6 else None
            drop=100*((clean.argmax(1)==labels).mean()-(reconstruct.argmax(1)==labels).mean())
            by_layer[str(l)]={"CE_denominator":denom,"CE_recovery":recovery,"accuracy_drop_pp":drop,
                              "existing_thresholds_met":bool(recovery is not None and recovery>=.9 and drop<=1)}
        result["technical_fidelity"]=by_layer
    dump(out/"completed.json",dict(conf,logits_sha256=sha(out/"logits.npz"),results=result))
    print("DUAL_DEV_COMPLETE",args.model,args.suite,flush=True)


if __name__=="__main__":
    main()
