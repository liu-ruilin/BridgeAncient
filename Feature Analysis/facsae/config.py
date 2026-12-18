import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
EXP = BASE / "Feature Analysis"
DATA = BASE / "data"
SAE_T = BASE / "SAE-T"
MODEL_ROOT = Path(os.environ.get("BRIDGEANCIENT_MODEL_ROOT", BASE / "models"))

SPLITS = ["discovery", "dev", "test"]


with (DATA / "phenomena.json").open(encoding="utf-8") as stream:
    PHENOMENA = {name: (entry["code"], entry["label"]) for name, entry in json.load(stream).items()}
PHEN_ORDER = list(PHENOMENA)
REPORT_PHEN = PHEN_ORDER


MODELS = {
    "Qwen3-8B":      {"path": "Qwen3-8B",      "instruct": True},
    "Qwen3-8B-Base": {"path": "Qwen3-8B-Base", "instruct": False},
}
SAE_MODELS = ["Qwen3-8B", "Qwen3-8B-Base"]


EVAL_FRAC = 0.05

SEED = 42
TOKEN_BUDGET = 4096


RUN_TAG = os.environ.get("FACSAE_RUN_TAG", "")
ACT_DIR = EXP / f"activations{RUN_TAG}"
FEAT_DIR = EXP / f"features{RUN_TAG}"
OUT_DIR = EXP / f"outputs{RUN_TAG}"
for _d in (ACT_DIR, FEAT_DIR, OUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
