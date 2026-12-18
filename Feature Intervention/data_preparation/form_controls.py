from shared.common import jsonl
from data_preparation.assemble_data import grams

IMPLEMENTATION = "union_of_within_span_bigrams"

def focal_grams(v):
    spans = v["focal_evidence"]
    for span in spans:
        assert v["text"][span["start"]:span["end"]] == span["text"], "Invalid evidence offsets"
    return set().union(*(grams(span["text"]) for span in spans))

def similarity(a, b):
    ga, gb = focal_grams(a), focal_grams(b)
    return len(ga & gb) / len(ga | gb) if ga | gb else 0.0

def assign(variants, rid, receiver_era, donor_era, receiver_form):
    scores = {
        df: [similarity(variants[f"{rid}:{receiver_era}{sr}{receiver_form}"],
                       variants[f"{rid}:{donor_era}{sd}{df}"])
             for sr in (0, 1) for sd in (0, 1)]
        for df in "AB"
    }
    high = max("AB", key=lambda f: sum(scores[f]))
    low = "B" if high == "A" else "A"
    margins = [a - b for a, b in zip(scores[high], scores[low])]
    return {"high_family": high, "low_family": low, "focus_margins": margins,
            "state_invariant_order_valid": min(margins) > 0,
            "implementation": IMPLEMENTATION}


def load_form_assignments(dataset, split, variants):
    parents = {variant["record_id"] for variant in variants.values()}
    assignments = {}
    for row in jsonl(dataset / "form_assignments.jsonl"):
        rid, era, form = key = (row["record_id"], row["receiver_era"], row["receiver_form"])
        if row["split"] != split or rid not in parents:
            continue
        other = {"C": "M", "M": "C"}[era]
        values = assign(variants, rid, era, other, form)
        if row["donor_era"] != other or any(row[k] != values[k] for k in ("high_family", "low_family")):
            raise ValueError(f"Form assignment differs for {key}")
        if key in assignments:
            raise ValueError(f"Duplicate form assignment for {key}")
        assignments[key] = {**row, **values}
    if len(assignments) != 4 * len(parents):
        raise ValueError(f"Incomplete form assignments for {split}")
    return assignments
