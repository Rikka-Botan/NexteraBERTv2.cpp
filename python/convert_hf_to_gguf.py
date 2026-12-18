#!/usr/bin/env python3
"""Convert a NexteraBERT v2 Hugging Face checkpoint to GGUF.

    python python/convert_hf_to_gguf.py RikkaBotan/NexteraBERTv2-tiny \
        --outfile models/NexteraBERTv2-tiny-f32.gguf

Three checkpoint layouts are read:

    encoder      pretrained backbone: bare encoder keys, masked-LM head in
                 ``mlm_head.safetensors``
    classifier   saved ``AutoModelForSequenceClassification`` / ``MultipleChoice`` /
                 ``TokenClassification`` / ``QuestionAnswering``: ``encoder.``-prefixed
                 keys plus the task head
    embedder     sentence-transformers model (``modules.json``): ``encoder.``-prefixed
                 keys, pooling from ``1_Pooling/config.json``

The output is a float GGUF (f32 or f16). Quantize it afterwards with
``nexterabertv2-quantize`` (the same split as llama.cpp's convert / llama-quantize).

Only numpy, safetensors and gguf are needed -- no torch. The file is self-contained:
hyperparameters, ``config.json`` verbatim, weights, the MLM head, the tokenizer
(``tokenizer.json`` verbatim under ``tokenizer.huggingface.json``) and, for a
classifier, its task and label names. Tensors keep their PyTorch names
(``blocks.3.attn.c_q.weight``), so ``python/nexterabert_v2_gguf.py`` can load a file
back into the PyTorch model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

import gguf

ARCH = "nexterabert_v2"
# the BGM2S mixer was called "bimamba2s" and "abgm2s" in older checkpoints
MIXER_ALIASES = {"bimamba2s": "bgm2s", "abgm2s": "bgm2s"}
SUPPORTED_MIXERS = ("lily", "swa", "attn", "bgm2s", "hra")
ENCODER_PREFIX = "encoder."

POOLED_HEAD = ("pooler.dense.weight", "pooler.norm.weight", "classifier.weight", "classifier.bias")
TOKEN_HEAD = ("head.dense.weight", "head.norm.weight", "classifier.weight", "classifier.bias")
TASKS = {
    "sequence-classification": ("ForSequenceClassification", POOLED_HEAD),
    "multiple-choice": ("ForMultipleChoice", POOLED_HEAD),
    "token-classification": ("ForTokenClassification", TOKEN_HEAD),
    "question-answering": ("ForQuestionAnswering", TOKEN_HEAD),
}
SOURCE_FILES = ["config.json", "model.safetensors", "mlm_head.safetensors", "tokenizer.json",
                "tokenizer_config.json", "modules.json", "1_Pooling/config.json",
                "sentence_bert_config.json"]


def split_checkpoint(state: dict) -> tuple[dict, dict]:
    """(encoder tensors under their bare names, everything else)."""
    if not any(k.startswith(ENCODER_PREFIX) for k in state):
        return dict(state), {}
    enc = {k[len(ENCODER_PREFIX):]: v for k, v in state.items() if k.startswith(ENCODER_PREFIX)}
    return enc, {k: v for k, v in state.items() if not k.startswith(ENCODER_PREFIX)}


def detect_task(cfg: dict, head: dict) -> str | None:
    if "classifier.weight" not in head:
        return None
    arch = " ".join(cfg.get("architectures") or [])
    for task, (marker, _) in TASKS.items():
        if marker in arch:
            return task
    return "token-classification" if "head.dense.weight" in head else "sequence-classification"


def label_names(cfg: dict, n_labels: int) -> list[str]:
    id2label = cfg.get("id2label") or {}
    names = [str(id2label.get(str(i), id2label.get(i, ""))) for i in range(n_labels)]
    return names if len(id2label) == n_labels and all(names) else []


def resolve_model_dir(model: str, revision: str | None) -> Path:
    p = Path(model)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, revision=revision, allow_patterns=SOURCE_FILES))


def convert(model: str, outfile: Path, outtype: str = "f32", revision: str | None = None,
            no_mlm_head: bool = False, task_arg: str = "auto", keep_pooler: bool = False,
            source_repo: str | None = None) -> dict:
    """Write ``outfile``. ``source_repo`` names the Hub repo of a local ``model`` directory
    (it is where the loader finds the model's Python code)."""
    src = resolve_model_dir(model, revision)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))

    block_types = [MIXER_ALIASES.get(t, t) for t in cfg["block_types"]]
    bad = sorted(set(block_types) - set(SUPPORTED_MIXERS))
    if bad:
        raise SystemExit(f"unsupported block_types {bad}; supported: {SUPPORTED_MIXERS}")

    state, head = split_checkpoint(load_file(str(src / "model.safetensors")))
    if "embedding.weight" not in state:
        raise SystemExit(f"{src / 'model.safetensors'} is not a NexteraBERT v2 checkpoint: "
                         "it has neither 'embedding.weight' nor 'encoder.embedding.weight'")

    embedder = (src / "modules.json").exists()
    task = detect_task(cfg, head) if task_arg == "auto" else None if task_arg == "none" else task_arg
    pooled_task = task is not None and TASKS[task][1] is POOLED_HEAD

    tensors: dict[str, np.ndarray] = {}
    for name, arr in state.items():
        # The pooler is only trained by a task that classifies its output.
        if name.startswith("pooler.") and not (pooled_task or keep_pooler):
            continue
        # Segment embeddings are zero until a pair task trains them, and add nothing then.
        if name == "token_type_embeddings.weight" and not np.any(arr != 0):
            continue
        # Conv1d depthwise weights are (C, 1, k): drop the group axis.
        if arr.ndim == 3 and arr.shape[1] == 1:
            arr = arr[:, 0, :]
        tensors[name] = arr

    labels: list[str] = []
    if task is not None:
        missing = [n for n in TASKS[task][1] if n not in head and n not in tensors]
        if missing:
            raise SystemExit(f"task '{task}' needs {missing}, which the checkpoint does not have")
        for name in TASKS[task][1]:
            if name in head:
                tensors[name] = head.pop(name)
        labels = label_names(cfg, tensors["classifier.bias"].shape[0])

    # The masked-LM head: next to the backbone, or inside a saved AutoModelForMaskedLM.
    has_mlm, mlm = False, None
    if task is None and "lm_head.bias" in head:
        mlm = {k: head.pop(k) for k in list(head) if k.startswith(("head.", "lm_head."))}
    elif (src / "mlm_head.safetensors").exists():
        mlm = load_file(str(src / "mlm_head.safetensors"))
    if mlm is not None and not no_mlm_head:
        tensors["mlm.dense.weight"] = mlm["head.dense.weight"]
        tensors["mlm.norm.weight"] = mlm["head.norm.weight"]
        tensors["mlm.bias"] = mlm["lm_head.bias"]
        if not cfg.get("tie_word_embeddings", True):      # untied decoder
            if "lm_head.weight" not in mlm:
                raise SystemExit("untied MLM decoder weight is missing from the checkpoint")
            tensors["mlm.decoder.weight"] = mlm["lm_head.weight"]
        has_mlm = True

    if task_arg == "none":
        head = {k: v for k, v in head.items() if not k.startswith(("classifier.", "head."))}
    if head:
        raise SystemExit(f"tensors this converter does not know: {sorted(head)}")

    kind = "embedder" if embedder else "classifier" if task else "encoder"
    pooling = ""
    if embedder:
        pool_cfg = json.loads((src / "1_Pooling" / "config.json").read_text(encoding="utf-8"))
        # sentence-transformers 5 writes "pooling_mode": "mean"; older versions one
        # boolean per mode ("pooling_mode_mean_tokens": true)
        modes = [k[len("pooling_mode_"):] for k, v in pool_cfg.items()
                 if k.startswith("pooling_mode_") and v is True]
        mode = pool_cfg.get("pooling_mode") or "+".join(modes)
        if mode not in ("mean", "mean_tokens"):
            raise SystemExit(f"only mean pooling is supported, the model uses '{mode}'")
        pooling = "mean"

    outfile.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(outfile), ARCH)
    if source_repo is None and not Path(model).is_dir():
        source_repo = model
    name = source_repo.split("/")[-1] if source_repo else src.name
    w.add_name(name)
    w.add_file_type(gguf.LlamaFileType.ALL_F32 if outtype == "f32"
                    else gguf.LlamaFileType.MOSTLY_F16)
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)

    n_embd, n_head = int(cfg["n_embd"]), int(cfg["n_head"])
    k = f"{ARCH}."
    w.add_string(k + "kind", kind)
    if source_repo:
        w.add_string(k + "source_repo", source_repo)
    w.add_string(k + "config_json", json.dumps(cfg, ensure_ascii=False))
    w.add_uint32(k + "vocab_size", int(cfg["vocab_size"]))
    w.add_uint32(k + "embedding_length", n_embd)
    w.add_uint32(k + "block_count", int(cfg["n_layer"]))
    w.add_uint32(k + "feed_forward_length", int(cfg["n_inter"]))
    w.add_uint32(k + "attention.head_count", n_head)
    w.add_uint32(k + "attention.head_count_kv", int(cfg["n_kv_head"]))
    w.add_array(k + "block_types", block_types)
    w.add_uint32(k + "lily.kernel_size", int(cfg.get("n_kernel", 7)))
    w.add_uint32(k + "swa.window", int(cfg.get("swa_window", 256)))
    chunk = cfg.get("bgm_chunk_size", cfg.get("abgm_chunk_size", cfg.get("bimamba_chunk_size", 64)))
    w.add_uint32(k + "bgm.chunk_size", int(chunk))
    w.add_float32(k + "rope.freq_base", float(cfg.get("rope_base", 100000)))
    w.add_float32(k + "swa.rope.freq_base", float(cfg.get("swa_rope_base", 10000)))
    w.add_uint32(k + "rope.ntk_train_length", int(cfg.get("rope_ntk_train_len", 0) or 0))
    w.add_string(k + "ssmax.mode", str(cfg.get("ssmax_mode", "sssmax")).lower())
    w.add_float32(k + "ssmax.base", float(cfg.get("ssmax_base", 0.1)))
    w.add_string(k + "attention.gate", str(cfg.get("attn_gate", "exclusive")).lower())
    w.add_string(k + "attention.gate_activation", str(cfg.get("gate_activation", "linear")).lower())
    w.add_string(k + "attention.qk_norm", str(cfg.get("attn_qk_norm", "dyt")).lower())
    mudd_layers = [int(i) for i in cfg.get("mudd_layers") or []]
    if mudd_layers:
        w.add_array(k + "mudd.layers", mudd_layers)
        w.add_uint32(k + "mudd.dim", int(cfg.get("mudd_dim", 64)))
        # one string per site, as the sources are lists of different lengths
        w.add_array(k + "mudd.sources",
                    [",".join(str(int(i)) for i in s) for s in cfg.get("mudd_sources") or []])
    w.add_bool(k + "mlm_head", has_mlm)
    if pooling:
        w.add_string(k + "pooling", pooling)
    if task is not None:
        w.add_string(k + "classifier.task", task)
        if labels:
            w.add_array(k + "classifier.labels", labels)

    w.add_string("tokenizer.huggingface.json",
                 (src / "tokenizer.json").read_text(encoding="utf-8"))
    if (src / "tokenizer_config.json").exists():
        w.add_string("tokenizer.huggingface.config_json",
                     (src / "tokenizer_config.json").read_text(encoding="utf-8"))
    w.add_uint32("tokenizer.ggml.cls_token_id", int(cfg["cls_token_id"]))
    w.add_uint32("tokenizer.ggml.seperator_token_id", int(cfg["sep_token_id"]))
    w.add_uint32("tokenizer.ggml.padding_token_id", int(cfg["pad_token_id"]))
    w.add_uint32("tokenizer.ggml.mask_token_id", int(cfg["mask_token_id"]))

    n_params = 0
    for tname in sorted(tensors):
        arr = tensors[tname]
        n_params += arr.size
        if arr.ndim == 0:
            arr = arr.reshape(1)
        # Only the GEMM weights are worth shrinking; everything else stays f32.
        is_matrix = arr.ndim == 2 and tname.endswith(".weight") and min(arr.shape) >= 32
        dtype = np.float16 if (outtype == "f16" and is_matrix) else np.float32
        w.add_tensor(tname, np.ascontiguousarray(arr.astype(dtype)))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    info = {"file": str(outfile), "kind": kind, "task": task, "tensors": len(tensors),
            "params": n_params, "mlm_head": has_mlm, "labels": labels,
            "mib": outfile.stat().st_size / 2**20, "config": cfg}
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model", help="local directory or Hub repo id")
    ap.add_argument("--outfile", required=True, type=Path)
    ap.add_argument("--outtype", choices=("f32", "f16"), default="f32",
                    help="storage type of the 2-D weights (default: f32)")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--source-repo", default=None,
                    help="Hub repo of a local model directory (recorded in the file)")
    ap.add_argument("--no-mlm-head", action="store_true",
                    help="leave the masked-LM head out (embedding-only file)")
    ap.add_argument("--task", choices=("auto", "none", *TASKS), default="auto",
                    help="classifier head to convert (default: what the checkpoint holds)")
    ap.add_argument("--pooler", action="store_true",
                    help="keep the pooler without a classifier on it (the pooler of a "
                         "pretrained backbone is untrained)")
    args = ap.parse_args()
    info = convert(args.model, args.outfile, args.outtype, args.revision,
                   args.no_mlm_head, args.task, args.pooler, args.source_repo)
    print(f"wrote {info['file']}  ({info['tensors']} tensors, {info['params']/1e6:.1f}M params, "
          f"{info['mib']:.1f} MiB, {args.outtype}, kind={info['kind']}, mlm_head={info['mlm_head']}"
          + (f", task={info['task']} ({len(info['labels']) or '?'} labels)" if info["task"] else "") + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
