import argparse
from pathlib import Path

import numpy as np

from shared.common import ROOT, WORK, dump, sha
from shared.models import MODEL_ROOT, RETOKENIZED_CORPORA, load_tokenizer
from interventions.run_l14 import read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=RETOKENIZED_CORPORA, default="internlm3-8b-instruct")
    name = parser.parse_args().model
    corpus_name, tokenizer_file = RETOKENIZED_CORPORA[name]
    out = ROOT / "SAE-T" / corpus_name
    base = ROOT / "SAE-T" / "corpus"
    source = read(base / "manifest.json")
    if (out / "manifest.json").is_file():
        print("CORPUS_ALREADY_PREPARED", flush=True)
        return
    out.mkdir(exist_ok=True)
    tok = load_tokenizer(name)
    source_hash = {"paired_line_manifest_sha256": sha(base / "manifest.json"),
                   "source_code_sha256": sha(Path(__file__)), "model": name,
                   "holdout": source["holdout"], "sequence_policy": source["sequence_policy"]}
    for era in ("ancient", "modern"):
        path = ROOT / "SAE-T" / f"corpus_{era}.txt"
        assert sha(path) == source[era]["source_sha256"]
        lines = path.read_text().split("\n")
        prior = np.load(base / f"{era}_index.npz")
        all_lines, unique_pos = np.unique(prior["line"], return_index=True)
        is_eval = prior["is_eval"][unique_pos]
        assert np.array_equal(prior["is_eval"], is_eval[np.searchsorted(all_lines, prior["line"])])
        ids, offset, sequence_lines, holdout = [], [0], [], []
        for start in range(0, len(all_lines), 2048):
            used = all_lines[start:start+2048]
            tokenized = tok([lines[i] for i in used], add_special_tokens=False)["input_ids"]
            for i, (line, tokens) in enumerate(zip(used, tokenized), start):
                assert tokens, line
                for left in range(0, len(tokens), 1024):
                    ids.extend(tokens[left:left+1024])
                    offset.append(len(ids))
                    sequence_lines.append(line)
                    holdout.append(is_eval[i])
        assert set(sequence_lines) == set(all_lines)
        offsets = np.asarray(offset, dtype=np.int64)
        holdout = np.asarray(holdout, dtype=bool)
        train = int(np.diff(offsets)[~holdout].sum())
        assert train >= 5_001_216
        np.save(out / f"{era}_ids.npy", np.asarray(ids, dtype=np.int32))
        np.savez(out / f"{era}_index.npz", offset=offsets, line=np.asarray(sequence_lines, dtype=np.int32), is_eval=holdout)
        source_hash[era] = {"sequences": len(sequence_lines), "source_lines": len(all_lines), "tokens": len(ids),
                            "train_tokens": train, "source_sha256": sha(path)}
        print("RETOKENIZED", era, source_hash[era], flush=True)

    import hashlib
    source_hash["tokenizer_sha256"] = hashlib.sha256((MODEL_ROOT / name / tokenizer_file).read_bytes()).hexdigest()
    dump(out / "manifest.json", source_hash)


if __name__ == "__main__":
    main()
