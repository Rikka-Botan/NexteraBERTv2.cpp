"""Load a NexteraBERT v2 GGUF file back into the PyTorch model.

    from nexterabert_v2_gguf import load_model, read_gguf

    model, tokenizer, meta = load_model("models/NexteraBERTv2-tiny-Q4_K_M.gguf")

Quantized tensors are dequantized to float32 with ggml's own block formats (the
``gguf`` package), so the model computes with exactly the weights a ggml runtime
would see. This is the reference used by ``python/verify.py`` to measure what a file
type costs in accuracy.

The model code is not in the GGUF file. It is taken from ``code_dir`` if given, else
downloaded from the Hub repo the file was converted from (``*.py`` only, no weights).
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

import gguf
from gguf import quants

ARCH = "nexterabert_v2"
FTYPES = {0: "F32", 1: "F16", 2: "Q4_0", 7: "Q8_0", 8: "Q5_0", 12: "Q3_K_M", 14: "Q4_K_S",
          15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K"}
# GGUF tensor name -> state_dict key, per model class
MLM_KEYS = {"mlm.dense.weight": "head.dense.weight", "mlm.norm.weight": "head.norm.weight",
            "mlm.bias": "lm_head.bias", "mlm.decoder.weight": "lm_head.weight"}
HEAD_PREFIXES = ("classifier.", "head.")
AUTO_CLASSES = {
    "sequence-classification": "AutoModelForSequenceClassification",
    "multiple-choice": "AutoModelForMultipleChoice",
    "token-classification": "AutoModelForTokenClassification",
    "question-answering": "AutoModelForQuestionAnswering",
}


def read_gguf(path, dequantize: bool = True):
    """(meta, tensors): the key/value pairs and {name: float32 array in PyTorch layout}."""
    reader = gguf.GGUFReader(str(path))
    meta = {key: field.contents() for key, field in reader.fields.items()
            if not key.startswith("GGUF.")}
    tensors, types = {}, {}
    for t in reader.tensors:
        shape = tuple(int(d) for d in reversed(t.shape))          # GGUF stores dims reversed
        types[t.name] = t.tensor_type.name
        if not dequantize:
            continue
        if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            arr = np.asarray(t.data, dtype=np.float32)
        else:
            arr = quants.dequantize(np.asarray(t.data), t.tensor_type)
        tensors[t.name] = np.ascontiguousarray(arr, dtype=np.float32).reshape(shape)
    meta["tensor_types"] = types
    return meta, tensors


def file_type(meta) -> str:
    return FTYPES.get(int(meta.get("general.file_type", 0)), str(meta.get("general.file_type")))


def code_directory(meta, code_dir=None) -> Path:
    """A directory with config.json (from the file) and the model's Python source."""
    if code_dir is None:
        repo = meta.get(f"{ARCH}.source_repo")
        if not repo:
            raise ValueError("the file names no source repo: pass code_dir "
                             "(a directory with modeling_nexterabert_v2*.py)")
        from huggingface_hub import snapshot_download
        code_dir = snapshot_download(repo, allow_patterns=["*.py"])
    out = Path(tempfile.mkdtemp(prefix="nbv2_gguf_"))
    for f in Path(code_dir).glob("*.py"):
        (out / f.name).write_bytes(f.read_bytes())
    (out / "config.json").write_text(meta[f"{ARCH}.config_json"], encoding="utf-8")
    (out / "tokenizer.json").write_text(meta["tokenizer.huggingface.json"], encoding="utf-8")
    if "tokenizer.huggingface.config_json" in meta:
        (out / "tokenizer_config.json").write_text(meta["tokenizer.huggingface.config_json"],
                                                   encoding="utf-8")
    return out


def load_model(path, code_dir=None, device="cpu"):
    """(model in eval mode, tokenizer, meta) of a GGUF file.

    The class follows the file: AutoModelForMaskedLM for an encoder with its MLM head,
    the task's AutoModelFor... for a classifier, AutoModel otherwise (an embedder is
    mean-pooled by the caller, see ``mean_pool``).
    """
    import torch
    import transformers

    meta, tensors = read_gguf(path)
    src = code_directory(meta, code_dir)
    config = transformers.AutoConfig.from_pretrained(src, trust_remote_code=True)
    task = meta.get(f"{ARCH}.classifier.task")
    if task:
        auto = AUTO_CLASSES[task]
    elif meta.get(f"{ARCH}.mlm_head"):
        auto = "AutoModelForMaskedLM"
    else:
        auto = "AutoModel"
    model = getattr(transformers, auto).from_config(config, trust_remote_code=True)

    target = model.state_dict()
    state = {}
    for name, arr in tensors.items():
        if name in MLM_KEYS:
            key = MLM_KEYS[name]
        elif name.startswith(HEAD_PREFIXES):
            key = name
        else:
            key = "encoder." + name
        if key not in target:
            raise KeyError(f"{name}: the model has no parameter '{key}'")
        if arr.size != target[key].numel():
            raise ValueError(f"{name}: {arr.shape} does not fit {tuple(target[key].shape)}")
        state[key] = torch.from_numpy(arr).reshape(target[key].shape)

    # What a file may leave out: the untrained pooler, all-zero segment embeddings
    # and a decoder tied to the embedding matrix.
    missing = sorted(set(target) - set(state))
    allowed = ("encoder.pooler.", "encoder.token_type_embeddings.", "lm_head.weight")
    unknown = [k for k in missing if not k.startswith(allowed)]
    if unknown:
        raise KeyError(f"the file lacks {unknown[:8]}{' ...' if len(unknown) > 8 else ''}")
    model.load_state_dict(state, strict=False)
    with torch.no_grad():
        if "encoder.token_type_embeddings.weight" in missing:
            model.state_dict()["encoder.token_type_embeddings.weight"].zero_()
        if "lm_head.weight" in missing:
            model.lm_head.weight = model.encoder.embedding.weight
    tokenizer = transformers.AutoTokenizer.from_pretrained(src)
    return model.to(device).eval(), tokenizer, meta


def mean_pool(hidden, attention_mask):
    """Mean over the real tokens: the pooling of the sentence-embedding files."""
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
