from pathlib import Path
import re

from transformers import AutoModelForCausalLM, AutoTokenizer

from shared.common import MODEL_ROOT
EXTENSION_LAYERS = {
    "Xunzi-Qwen3-8B": (14,),
    "internlm3-8b-instruct": (13, 19),
    "GLM-4-9B-0414": (16,),
}
MODELS = ("Qwen3-8B", "Qwen3-8B-Base", *EXTENSION_LAYERS)
RETOKENIZED_CORPORA = {
    "internlm3-8b-instruct": ("corpus_internlm3", "tokenizer.model"),
    "GLM-4-9B-0414": ("corpus_glm4", "tokenizer.json"),
}


def corpus_directory(model):
    return RETOKENIZED_CORPORA.get(model, ("corpus", None))[0]


def load_tokenizer(model):
    return AutoTokenizer.from_pretrained(
        MODEL_ROOT / model, local_files_only=True, trust_remote_code=model == "internlm3-8b-instruct"
    )


def load_model(model, dtype):
    return AutoModelForCausalLM.from_pretrained(
        MODEL_ROOT / model, local_files_only=True, trust_remote_code=model == "internlm3-8b-instruct",
        torch_dtype=dtype, device_map="cuda", attn_implementation="sdpa",
    ).eval()


def encode_offsets(tokenizer, prompt):
    if tokenizer.is_fast:
        return tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)

    added = tokenizer.get_added_vocab()
    splitter = re.compile("(" + "|".join(re.escape(x) for x in sorted(added, key=len, reverse=True)) + ")")
    ids, offsets = [], []
    cursor = 0
    for part in splitter.split(prompt):
        if part in added:
            ids.append(added[part])
            offsets.append((cursor, cursor + len(part)))
        elif part:
            proto = tokenizer.sp_model.encode_as_immutable_proto(part)
            for piece in proto.pieces:
                assert part[piece.begin:piece.end] == piece.surface
                ids.append(piece.id)
                offsets.append((cursor + piece.begin, cursor + piece.end))
        cursor += len(part)
    assert ids == tokenizer.encode(prompt, add_special_tokens=False), "SentencePiece offsets do not reproduce model input"
    return {"input_ids": ids, "offset_mapping": offsets}


def answer_token_ids(tokenizer):
    labels = [tokenizer.encode(label, add_special_tokens=False) for label in "AB"]
    assert all(len(ids) == 1 for ids in labels)
    assert labels[0] != labels[1]
    return [ids[0] for ids in labels]


def prompt_for(tokenizer, model, content):
    if model.endswith("-Base"):
        return content + "\n答案："
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
