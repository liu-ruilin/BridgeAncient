import numpy as np
import torch

from shared.common import dump, jsonl, sha
from shared.models import load_model, load_tokenizer
from feature_analysis.project_fixed_basis import OUT, TRACE, normalized_topk, variant_inputs
from interventions.run_l14 import DATA, MODELS, frozen, read
from sae_training.topk_ln import TopKSAE


def main():
    model = MODELS[0]
    path = OUT / model
    done = path / "completed.json"
    baseline = read(done)
    _, _, weight, _ = frozen(model)
    assert sha(weight) == baseline["weights_sha256"]
    example = baseline["discovery_examples"]["negation_scope"]["variants"]
    initial = example["receiver"]
    rid, form = initial.rsplit(":", 1)
    assert form in ("C0A", "C0B")
    negated_classical = f"{rid}:C1{form[-1]}"
    negated_modern = example["S1_L"]
    names = [negated_classical, negated_modern]
    variants = {v["variant_id"]: v for v in jsonl(DATA / "discovery/variants.jsonl")
                if v["variant_id"] in names}
    assert set(variants) == set(names) and all(v["state"] == 1 for v in variants.values())
    tok = load_tokenizer(model)
    rows = [variants[name] for name in names]
    seq, positions, offsets, _ = zip(*(variant_inputs(tok, model, row) for row in rows))
    prior = baseline["token_traces"][negated_modern]
    feature_ids = prior["feature_ids"]
    traces = {name: {"text": row["text"], "evidence": row["focal_evidence"],
                     "offsets": offsets[i], "feature_ids": feature_ids,
                     "tokens": tok.convert_ids_to_tokens([seq[i][j] for j in positions[i]]), "activations": {}}
              for i, (name, row) in enumerate(zip(names, rows))}
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    lm = load_model(model, torch.float32)
    lm.model.layers = torch.nn.ModuleList(lm.model.layers[:max(TRACE)])
    sae = TopKSAE(k=128).cuda().eval().requires_grad_(False)
    sae.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True)["state"])
    ids = torch.full((len(rows), max(map(len, seq))), tok.eos_token_id, dtype=torch.long, device="cuda")
    mask = torch.zeros_like(ids)
    for i, ids_row in enumerate(seq):
        ids[i, :len(ids_row)] = torch.tensor(ids_row, device="cuda")
        mask[i, :len(ids_row)] = 1
    selected = torch.tensor(feature_ids, device="cuda")

    def capture(layer):
        def hook(_m, _a, out):
            hidden = out[0] if isinstance(out, tuple) else out
            for i, name in enumerate(names):
                values, indices = normalized_topk(sae, hidden[i, positions[i]])
                exact = torch.where(indices[:, :, None] == selected[None, None, :], values[:, :, None], 0).sum(1)
                traces[name]["activations"][str(layer)] = exact.tolist()
        return hook

    handles = [lm.model.layers[layer-1].register_forward_hook(capture(layer)) for layer in TRACE]
    try:
        with torch.inference_mode():
            lm.model(input_ids=ids, attention_mask=mask, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    replay = traces[negated_modern]
    assert replay["tokens"] == prior["tokens"] and list(replay["offsets"]) == [tuple(x) for x in prior["offsets"]]
    for layer in TRACE:
        np.testing.assert_allclose(replay["activations"][str(layer)], prior["activations"][str(layer)], rtol=1e-5, atol=1e-4)
    dump(path / "parallel_negated_trace.json", {"model": model, "source_projection_sha256": sha(done),
         "receiver_flip": negated_classical, "matched_modern": negated_modern,
         "cohort": "same fixed Discovery parent, conditioned on annotated negated semantic state",
         "trace": traces[negated_classical]})
    print("PARALLEL_NEGATED_TRACE_READY", negated_classical, negated_modern, flush=True)


if __name__ == "__main__":
    main()
