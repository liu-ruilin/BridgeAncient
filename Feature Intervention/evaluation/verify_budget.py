import numpy as np

from shared.common import dump, sha
from metrics.intervention_metrics import PairedTest
from interventions.run_l14 import BUDGETS, MODELS, POST, conditions, frozen, read


def main():
    persisted = read(POST / "tables/budget_paired_metrics.json")
    freeze = read(POST / "budget_freeze.json")
    audit = {}
    for model in MODELS:
        run = POST / "budget" / model
        done = read(run / "completed.json")
        formal, discovery, _, reference = frozen(model)
        specs = conditions("budget")
        assert done["model"] == model and done["suite"] == "budget"
        assert done["specs"] == [list(x) for x in specs]
        assert done["readouts"] == done["checks"]["next"] == reference["readouts"] == 12896
        assert done["parent_test_sha256"] == sha(formal / "completed.json")
        assert done["logits_sha256"] == sha(run / "logits.npz")
        assert done["selection_sha256"] == sha(discovery / "selected_features.json")
        assert freeze[model]["budget_selection_sha256"] == sha(run / "selected_budgets.json")
        assert freeze[model]["discovery_selection_sha256"] == done["selection_sha256"]
        assert freeze[model]["frozen_before_new_budget_scoring"]
        checks = done["checks"]["first_batch_cached_vs_direct"]
        assert set(checks) == {x[0] for x in specs} and all(v == 0 for v in checks.values())
        assert done["checks"]["max_anchor_replay_error"] < 1e-4
        test = PairedTest(formal)
        with np.load(run / "logits.npz") as logs:
            assert set(logs.files) == set(checks)
            assert all(logs[n].shape == (12896,2) and np.isfinite(logs[n]).all() for n in logs.files)
            new = {n: test.margin(logs[n]) for n in logs.files}
        suites = {**new, **{n: test.margin(test.logs[n]) for n in
                  ("K32_S1_L", "within_K32_S1_L", "K32_S0_L", "all_sae_S1_L", "dense_S1_L",
                   "random0_S1_L", "random1_S1_L", "random2_S1_L")}}
        contrasts = {"128_minus_32": ("K128_S1_L", "K32_S1_L"),
                     "full_minus_128": ("all_sae_S1_L", "K128_S1_L"),
                     "dense_minus_full": ("dense_S1_L", "all_sae_S1_L")}
        for k in sorted((*BUDGETS,32)):
            rand = [f"K{k}_random{i}_S1_L" if k != 32 else f"random{i}_S1_L" for i in range(3)]
            suites[f"random_at_{k}"] = np.mean([suites[n] for n in rand], axis=0)
            within = f"K{k}_within_S1_L" if k != 32 else "within_K32_S1_L"
            contrasts[f"cross_minus_random_{k}"] = f"K{k}_S1_L", f"random_at_{k}"
            contrasts[f"cross_minus_within_{k}"] = f"K{k}_S1_L", within
            contrasts[f"cross_minus_S0_{k}"] = f"K{k}_S1_L", f"K{k}_S0_L"
        arrays = {}
        for key in test.units:
            item = {n: test.values(v, key)[:, :2] for n, v in suites.items()}
            diff = {out: np.column_stack((item[a][:,0]-item[b][:,0], item[a][:,1]))
                    for out,(a,b) in contrasts.items()}
            arrays[key] = {**{n: item[n] for n in ("K128_S1_L","K32_S1_L","all_sae_S1_L")}, **diff}
        stats = {era: test.macro(era, arrays) for era in "CM"}
        for era in "CM":
            expected = persisted[model][era]
            for name, measured in (("K128_S1_L",expected["budget"]),("K32_S1_L",expected["five"]),
                                   ("all_sae_S1_L",expected["five"])):
                assert np.isclose(stats[era][name]["R"], measured[name]["R"], atol=1e-12)
        audit[model] = {"parents": 806, "readouts": 12896, "additional_conditions": len(specs),
                       "max_anchor_replay_error": done["checks"]["max_anchor_replay_error"],
                       "max_cached_vs_direct_error": max(checks.values()), "numeric_checks_passed": True,
                       "paired_source_cluster_results": stats}
    dump(POST / "tables/budget_verification.json", audit)
    print("BUDGET_VERIFICATION_READY", len(audit), flush=True)


if __name__ == "__main__":
    main()
