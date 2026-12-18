import numpy as np

from shared.common import dump, jsonl, sha
from metrics.intervention_metrics import DIRECTION, PairedTest
from interventions.run_l14 import DATA, MODELS, POST, frozen, read
from metrics.summarize_interventions import PHENS


def main():
    directory = POST / "tables"
    geometry = read(directory / "decoder_geometry.json")
    sliced = read(directory / "classical_sentence_ppl_slices.json")
    summaries = {}
    raw = []
    variant_path = DATA / "test/variants.jsonl"
    expected = {v["variant_id"] for v in jsonl(variant_path) if v["side"] == "C"}
    assert len(expected) == 3224
    variant_sha = sha(variant_path)
    for model in MODELS:
        result = read(directory / f"classical_sentence_ppl_{model}.json")
        assert result["model"] == model and result["variants_sha256"] == variant_sha
        assert expected == set(result["variant_mean_nll"])
        scores = result["parent_mean_nll"]
        assert len(scores) == 806 and np.isfinite(list(scores.values())).all()
        ranked = sorted(scores, key=lambda pid: (scores[pid], pid))
        low = set(ranked[:403])
        for pid, value in scores.items():
            group = [x for vid, x in result["variant_mean_nll"].items() if vid.rsplit(":", 1)[0] == pid]
            assert len(group) == 4 and np.isclose(np.mean(group), value, atol=1e-12)
        test = PairedTest(frozen(model)[0])
        assert set(scores) == set(test.clusters)
        target = test.margin(test.logs["K32_S1_L"])
        g = geometry[model]
        overlap = np.mean([v["overlap"] for v in g.values()])
        cosine = np.mean([v["selected"] for v in g.values()])
        random = np.mean([v["random"] for v in g.values()])
        summaries[model] = {}
        for era, direction in DIRECTION.items():
            row = sliced[model][era]
            averages = {}
            for split, is_low in (("low", True), ("high", False)):
                parts = []
                for ph, n in zip(PHENS, row[split]["counts"]):
                    key = era, ph
                    indices = [i for i, pid in enumerate(test.units[key][0]) if (pid in low) == is_low]
                    assert len(indices) == n
                    delta, gap = test.values(target, key)[indices, :2].mean(axis=0)
                    raw.append({"model": model, "direction": direction, "phenomenon": ph, "ppl_group": split,
                                "parents": n, "delta_LD": delta, "counterfactual_LD_gap": gap, "R_percent": 100*delta/gap})
                    parts.append((delta, gap))
                assert sum(row[split]["counts"]) == 403
                assert np.isclose(np.mean([a/b for a,b in parts]), row[split]["R"], atol=1e-12)
                averages[split] = np.mean(parts, axis=0)
            lo, hi = [-x for x in reversed(row["difference_pp_CI"])]
            diff = -row["difference_pp"]
            ld0, ld1 = (averages[k][0] for k in ("low", "high"))
            summaries[model][era] = {
                "low": row["low"], "high": row["high"], "high_minus_low_pp": diff,
                "high_minus_low_pp_CI": [lo, hi], "delta_LD_low": float(ld0),
                "delta_LD_high": float(ld1), "mean_overlap": float(overlap),
                "mean_decoder_cosine": float(cosine), "mean_random_decoder_cosine": float(random),
            }
    dump(directory / "ppl_geometry_metrics.json", {"summary": summaries, "per_phenomenon": raw})


if __name__ == "__main__":
    main()
