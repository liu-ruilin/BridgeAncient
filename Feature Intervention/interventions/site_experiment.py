import argparse
from pathlib import Path

import numpy as np
import torch

from shared.common import WORK, dump, jsonl, seed, sha
from data_preparation.form_controls import assign, load_form_assignments
from interventions.intervene_selected_main import write_dual
from feature_analysis.localize_features import pack
from shared.models import answer_token_ids, load_model
from interventions.run_l14 import DATA, MODELS, POST, feature_indices, frozen, read, test_items
from sae_training.topk_ln import TopKSAE

OUT = POST / "site_analysis"
CONDITIONS = {
    14: {
        "focal_top32": ("focal", "low", False),
        "focal_dense": ("focal", "low", True),
        "text_top32": ("text", "low", False),
        "text_dense": ("text", "low", True),
    },
    27: {
        "K32_S1_H": ("dual", "high", False),
        "within_K32_S1_L": ("dual", "within", False),
        "readout_dense": ("readout", "low", True),
    },
}


def archive(model, layer):
    if layer == 14:
        return frozen(model)[:3]
    return (
        WORK / "outputs" / f"intervention_l{layer}_test_{model}",
        WORK / "outputs" / f"discovery_l{layer}_dual_{model}",
        WORK / "sae" / f"{model}-tokenln-k128-l7-l27/layer_{layer:02d}.pt",
    )


def donors_for(items, variants):
    index = {(r["rid"], r["era"], r["state"], r["form"], r["order"]): i for i, r in enumerate(items)}
    mapping = load_form_assignments(DATA, "test", variants)
    assert len(index) == len(items) and len(mapping) == 4 * 806
    assert all(m["state_invariant_order_valid"] for m in mapping.values())
    within = {}
    for rid, era, form in mapping:
        a = assign(variants, rid, era, era, form)
        assert a["state_invariant_order_valid"], (rid, era, form)
        within[rid, era, form] = a["low_family"]
    pairs = {name: [] for name in ("low", "high", "within")}
    for row in items:
        rid, era, state, form, order = (row[k] for k in ("rid", "era", "state", "form", "order"))
        m = mapping[rid, era, form]
        assert m["donor_era"] == ("M" if era == "C" else "C")
        pairs["low"].append(index[rid, m["donor_era"], 1-state, m["low_family"], order])
        pairs["high"].append(index[rid, m["donor_era"], 1-state, m["high_family"], order])
        pairs["within"].append(index[rid, era, 1-state, within[rid, era, form], order])
    return {k: np.array(v, dtype=np.int64) for k, v in pairs.items()}


def hidden(output):
    return output[0] if isinstance(output, tuple) else output


def load_sae(path, layer):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["layer"] == layer and ck["config"]["k"] == 128
    sae = TopKSAE(k=128).cuda().eval().requires_grad_(False)
    sae.load_state_dict(ck["state"])
    return sae


def anchors(items, tok):
    ids, mask, batch, text = pack(items, tok)
    focal = torch.tensor([row["focus_pos"] for row in items], device=ids.device)
    end = mask.sum(1) - 1
    assert bool((focal <= text).all()) and bool((text < end).all())
    return ids, mask, batch, focal, text, end


def prepare(model):
    formal, discovery14, checkpoint14 = archive(model, 14)
    late, discovery27, checkpoint27 = archive(model, 27)
    cfg14, cfg27 = (read(p / "completed.json") for p in (formal, late))
    for cfg, selection, checkpoint in ((cfg14, discovery14, checkpoint14), (cfg27, discovery27, checkpoint27)):
        assert cfg.get("model") == model and cfg["split"] == "test"
        assert cfg["anchor"] == "focus_and_sentence_end" and cfg["batch"] == 16
        assert cfg["checks"]["next"] == cfg["readouts"] == 12896 and cfg["parents"] == 806
        assert cfg["dataset_records_sha256"] == sha(DATA / "test/records.jsonl")
        assert cfg["dataset_variants_sha256"] == sha(DATA / "test/variants.jsonl")
        assert cfg["mapping_sha256"] == sha(DATA / "form_assignments.jsonl")
        assert cfg["selection_sha256"] == sha(selection / "selected_features.json")
        assert cfg["sae_sha256"] == sha(checkpoint)
    tok, items, variants = test_items(model, formal)
    assert read(late / "items.json") == [{k: v for k, v in row.items() if k != "ids"} for row in items]
    assert all(0 <= row["focus_pos"] <= row["pos"] < len(row["ids"])-1 for row in items)
    donors = donors_for(items, variants)
    with np.load(formal / "logits.npz") as baseline, np.load(late / "logits.npz") as later:
        clean = baseline["clean"]
        assert np.array_equal(clean, later["clean"])
        dual_refs = {
            14: (baseline["K32_S1_L"], baseline["dense_S1_L"]),
            27: (later["K32_S1_L"], later["dense_S1_L"]),
        }
    config = {
        "model": model, "split": "test", "readouts": len(items), "parents": 806,
        "batch": cfg14["batch"], "conditions": [{k: list(v) for k, v in s.items()} for s in CONDITIONS.values()],
        "input_archives": {str(l): sha(p / "completed.json") for l, p in ((14, formal), (27, late))},
        "selection_sha256": {str(l): c["selection_sha256"] for l, c in ((14, cfg14), (27, cfg27))},
        "sae_sha256": {str(l): c["sae_sha256"] for l, c in ((14, cfg14), (27, cfg27))},
        "source_sha256": sha(Path(__file__).resolve()),
        "readout_site": "last non-padding prompt token, as entered into the model",
        "readout_donor": "last non-padding token of the original cross-era S1-L donor prompt with same question and option order",
        "precision": "FP32 TF32 off",
        "coincident_pre_question_readouts": sum(row["focus_pos"] == row["pos"] for row in items),
    }
    return (formal, tok, items, donors, clean, dual_refs, config,
            {14: discovery14, 27: discovery27}, {14: checkpoint14, 27: checkpoint27})


@torch.inference_mode()
def run(model, prepare_only):
    formal, tok, items, donors, clean, dual_refs, config, selections, checkpoints = prepare(model)
    if prepare_only:
        print("INPUTS VERIFIED", model, config["readouts"], config["coincident_pre_question_readouts"], flush=True)
        return
    out = OUT / model
    out.mkdir(parents=True, exist_ok=True)
    config_path, completed, progress = (out / name for name in ("config.json", "completed.json", "progress.json"))
    logits_path = out / "logits.npz"
    if config_path.exists():
        assert read(config_path) == config, "Cannot resume with different inputs"
    else:
        dump(config_path, config)
    if completed.exists():
        assert read(completed)["logits_sha256"] == sha(logits_path)
        return

    seed()
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    llm = load_model(model, torch.float32).requires_grad_(False)
    llm.config.use_cache = False
    body, head = llm.model, llm.get_output_embeddings()
    layers = body.layers
    targets = {l: layers[l-1] for l in CONDITIONS}
    original = [block.forward for block in layers[:max(CONDITIONS)]]
    label_ids = answer_token_ids(tok)
    weights = head.weight[label_ids]
    bias = head.bias[label_ids] if head.bias is not None else None
    batch_size = config["batch"]
    sae = {l: load_sae(p, l) for l, p in checkpoints.items()}
    feature_ids = {l: feature_indices(items, read(p / "selected_features.json"), 32, None)
                   for l, p in selections.items()}

    def project(ids, mask, batch, readout):
        state = body(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        return torch.nn.functional.linear(state[batch, readout], weights, bias)

    late_path = out / "l27_anchors.npy"
    if not late_path.exists():
        tmp = out / "l27_anchors.tmp.npy"
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(items), 3, 4096))
        body.layers = torch.nn.ModuleList(layers[:27])
        try:
            for start in range(0, len(items), batch_size):
                stop = min(start + batch_size, len(items))
                ids, mask, batch, focal, text, readout = anchors(items[start:stop], tok)
                positions = torch.stack((focal, text, readout), dim=1)
                def capture(_layer, _args, output):
                    arr[start:stop] = hidden(output)[batch[:, None], positions].cpu().numpy()
                hook = targets[27].register_forward_hook(capture)
                try:
                    body(input_ids=ids, attention_mask=mask, use_cache=False)
                finally:
                    hook.remove()
                if start % 512 == 0:
                    print("L27 ANCHORS", model, stop, len(items), flush=True)
        finally:
            body.layers = layers
        arr.flush()
        del arr
        tmp.replace(late_path)

    anchor_cache = {14: np.load(formal / "anchor_hidden.npy", mmap_mode="r"),
                    27: np.load(late_path, mmap_mode="r")}
    assert anchor_cache[14].shape == (len(items), 2, 4096)
    assert anchor_cache[27].shape == (len(items), 3, 4096)
    assert all(np.isfinite(a).all() for a in anchor_cache.values())
    names = {name for cases in CONDITIONS.values() for name in cases}
    if progress.exists():
        state = read(progress)
        with np.load(logits_path) as z:
            results = {k: z[k] for k in z.files}
        assert set(results) == names and all(np.isfinite(x[:state["next"]]).all() for x in results.values())
    else:
        state = {"next": 0, "clean_logit_max_error": 0.0, "anchor_max_error": {"14": 0.0, "27": 0.0},
                 "first_batch_cached_vs_direct": {}, "first_batch_dual_vs_archive": {}}
        results = {name: np.full_like(clean, np.nan) for name in names}

    for start in range(state["next"], len(items), batch_size):
        stop = min(start + batch_size, len(items))
        ids, mask, batch, focal, text, readout = anchors(items[start:stop], tok)
        positions = {"focal": focal, "text": text, "readout": readout}
        slots = {"focal": 0, "text": 1, "readout": 2}
        captured = {}
        def collect(l):
            def capture(_m, _a, o):
                captured[l] = o
            return capture
        hooks = [target.register_forward_hook(collect(l)) for l, target in targets.items()]
        try:
            raw_clean = project(ids, mask, batch, readout)
        finally:
            for hook in hooks:
                hook.remove()
        err = float(np.max(np.abs(raw_clean.cpu().numpy() - clean[start:stop])))
        assert err == 0, ("archived clean replay", model, start, err)
        state["clean_logit_max_error"] = max(state["clean_logit_max_error"], err)
        for l, specs in CONDITIONS.items():
            target = targets[l]
            saved = captured[l]
            tuple_output = isinstance(saved, tuple)
            sites = torch.stack((focal, text, readout) if l == 27 else (focal, text), dim=1)
            receiver = hidden(saved)[batch[:, None], sites]
            expected = torch.from_numpy(np.array(anchor_cache[l][start:stop], copy=True)).cuda()
            gap = float((receiver - expected).abs().max())
            assert gap < 1e-4, ("archived anchor replay", model, l, start, gap)
            state["anchor_max_error"][str(l)] = max(state["anchor_max_error"][str(l)], gap)
            selected = torch.as_tensor(feature_ids[l][start:stop], device="cuda")
            zr = sae[l].encode(receiver[:, :2])
            decoder = sae[l].decoder[selected]
            needed = {spec[1] for spec in specs.values()} | ({"low"} if start == 0 else set())
            donor_states = {kind: torch.from_numpy(anchor_cache[l][donors[kind][start:stop]]).cuda()
                            for kind in needed}
            changes = {}
            for kind in {spec[1] for spec in specs.values() if not spec[2]} | ({"low"} if start == 0 else set()):
                zd = sae[l].encode(donor_states[kind][:, :2])
                difference = (zd-zr).gather(2, selected[:, None, :].expand(-1, 2, -1))
                changes[kind] = torch.einsum("bsk,bkd->bsd", difference, decoder)

            def identity(h, *_a, **_kw):
                return (h,) if tuple_output else h

            def restore(*_a, **_kw):
                return saved

            def rerun(site, kind, dense, *, compare=False):
                values = donor_states[kind] if dense else changes[kind]
                def patch(_m, _a, output):
                    h = hidden(output)
                    if site == "dual":
                        patched = write_dual(h, batch, focal, text, values, replace=dense)
                    else:
                        patched = h.clone()
                        pos, slot = positions[site], slots[site]
                        if dense:
                            patched[batch, pos] = values[:, slot]
                        else:
                            patched[batch, pos] += values[:, slot]
                    return (patched,) + output[1:] if tuple_output else patched
                hook = target.register_forward_hook(patch)
                try:
                    direct = project(ids, mask, batch, readout) if compare else None
                    try:
                        for block in layers[:l-1]:
                            block.forward = identity
                        target.forward = restore
                        accelerated = project(ids, mask, batch, readout)
                    finally:
                        for block, function in zip(layers[:l], original):
                            block.forward = function
                finally:
                    hook.remove()
                diff = float((direct-accelerated).abs().max()) if compare else None
                assert diff in (None, 0.0), ("cached versus direct replay", model, l, site, kind, diff)
                return accelerated.cpu().numpy(), diff

            if start == 0:
                for idx, dense in enumerate((False, True)):
                    logits, _ = rerun("dual", "low", dense, compare=True)
                    check = float(np.max(np.abs(logits - dual_refs[l][idx][start:stop])))
                    assert check == 0, ("reference dual result replay", model, l, dense, check)
                    state["first_batch_dual_vs_archive"][f"{l}:{'dense' if dense else 'top32'}"] = check
            for name, (site, kind, dense) in specs.items():
                logits, diff = rerun(site, kind, dense, compare=start == 0)
                results[name][start:stop] = logits
                if start == 0:
                    state["first_batch_cached_vs_direct"][name] = diff
                if l == 14:
                    same = (focal == text).cpu().numpy()
                    ref = dual_refs[l][int(dense)][start:stop][same]
                    assert np.array_equal(logits[same], ref), ("coincident site result", model, name, start)
        state["next"] = stop
        if start % 256 == 0 or stop == len(items):
            tmp = out / "logits.tmp.npz"
            np.savez(tmp, **results)
            tmp.replace(logits_path)
            dump(progress, state)
            print("TEST INTERVENTIONS", model, stop, len(items), flush=True)
    assert all(np.isfinite(x).all() for x in results.values())
    dump(completed, {**config, "checks": state, "logits_sha256": sha(logits_path)})
    print("TEST COMPLETE", model, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    run(args.model, args.prepare_only)
