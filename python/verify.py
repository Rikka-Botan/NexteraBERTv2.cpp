#!/usr/bin/env python3
"""Measure what each GGUF file type costs in accuracy, against the PyTorch fp32 model.

    python python/verify.py RikkaBotan/NexteraBERTv2-tiny \
        models/NexteraBERTv2-tiny-f32.gguf models/NexteraBERTv2-tiny-Q4_K_M.gguf

The first argument is the original Hub repo (the reference); the rest are GGUF files
converted from it. By default each file runs in the C++ runtime (``--runtime cpp``,
the library built from ``src/nexterabertv2.cpp``): what is measured is what a user of
the file gets, weight quantization and the runtime's int8 arithmetic together.
``--runtime torch`` instead dequantizes the file into the same PyTorch model
(``nexterabert_v2_gguf.load_model``), which isolates the quantization of the weights.
What is measured follows the kind of model:

    encoder      masked-LM top-1 accuracy on masked positions, agreement with the
                 reference's prediction, cosine of the mean-pooled hidden states
    classifier   the task metric on the validation set (GLUE tasks, JSTS), agreement
                 of the predictions, cosine of the logits (a regression head has one
                 score per example: the correlation of the scores is reported instead)
    embedder     Spearman correlation on STS-B / JSTS, cosine with the reference
                 embeddings

The f32 file must reproduce the reference to float rounding; the script fails if it
does not (``--tolerance``).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nexterabert_v2_gguf import ARCH, file_type, load_model, mean_pool  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

# GLUE task -> (text columns, validation split, metric)
GLUE = {"cola": (("sentence",), "validation", "mcc"),
        "sst2": (("sentence",), "validation", "acc"),
        "mrpc": (("sentence1", "sentence2"), "validation", "f1"),
        "stsb": (("sentence1", "sentence2"), "validation", "spearman"),
        "qqp": (("question1", "question2"), "validation", "acc"),
        "mnli": (("premise", "hypothesis"), "validation_matched", "acc"),
        "qnli": (("question", "sentence"), "validation", "acc"),
        "rte": (("sentence1", "sentence2"), "validation", "acc")}


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def metric(name, pred, gold):
    pred, gold = np.asarray(pred), np.asarray(gold)
    if name == "spearman":
        return spearman(pred, gold)
    if name == "acc":
        return float((pred == gold).mean())
    if name == "mlm_top1":
        return float((pred == gold).mean())
    tp = float(((pred == 1) & (gold == 1)).sum()); tn = float(((pred == 0) & (gold == 0)).sum())
    fp = float(((pred == 1) & (gold == 0)).sum()); fn = float(((pred == 0) & (gold == 1)).sum())
    if name == "f1":
        return 2 * tp / max(1.0, 2 * tp + fp + fn)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))          # mcc
    return (tp * tn - fp * fn) / den if den else 0.0


HF_PARQUET = "hf://datasets/{}@refs%2Fconvert%2Fparquet/{}"
# JGLUE-suite task -> (dataset repo, validation file, text columns, label column, metric).
# A model is checked on the kind of text it was fine-tuned on: a classifier fed
# something else sits near its decision boundary, and tiny weight changes then flip
# predictions that mean nothing. Tasks whose data is not on the Hub as parquet
# borrow the closest set (no labels: agreement with the fp32 model only).
JA_TASKS = {
    "jsts": ("shunk031/JGLUE", "JSTS/validation/0000.parquet", ("sentence1", "sentence2"), "label", "spearman"),
    "jnli": ("shunk031/JGLUE", "JNLI/validation/0000.parquet", ("sentence1", "sentence2"), None, None),
    "jsick": ("shunk031/JGLUE", "JNLI/validation/0000.parquet", ("sentence1", "sentence2"), None, None),
    "kurte": ("shunk031/JGLUE", "JNLI/validation/0000.parquet", ("sentence1", "sentence2"), None, None),
    "jsnli": ("shunk031/jsnli", "with-filtering/validation/0000.parquet", ("premise", "hypothesis"), None, None),
    "jcola": ("shunk031/JGLUE", "JCoLA/validation/0000.parquet", ("sentence",), None, None),
    "marc_ja": ("shunk031/JGLUE", "MARC-ja/jglue-validation.parquet", ("sentence",), None, None),
    "wrime": ("llm-book/wrime-sentiment", "default/validation/0000.parquet", ("sentence",), "label", "acc"),
    "toxicity": ("llm-book/wrime-sentiment", "default/validation/0000.parquet", ("sentence",), None, None),
    "livedoor": ("shunk031/JGLUE", "MARC-ja/jglue-validation.parquet", ("sentence",), None, None),
}


def unsegment(text):
    """Drop word-segmentation spaces (JSNLI is distributed segmented)."""
    import re
    text = re.sub(r"\s+", " ", text.strip())
    return re.sub(r"(?<=[^A-Za-z0-9]) | (?=[^A-Za-z0-9])", "", text)


def load_pairs(lang, task, limit):
    """(first texts, second texts or None, labels or None, metric or None, choices or None).

    ``choices`` is set for a multiple-choice task: the candidate answers of each question.
    """
    from datasets import load_dataset
    choices = None
    if lang == "en":
        name = task if task in GLUE else "stsb"
        cols, split, met = GLUE[name]
        ds = load_dataset("nyu-mll/glue", name, split=split)
        labels = list(ds["label"])
    elif task == "jcomqa":
        ds = load_dataset("sbintuitions/JCommonsenseQA", split="validation")
        cols, met, labels = ("question",), "acc", [int(x) for x in ds["label"]]
        choices = [list(c) for c in zip(*(ds[f"choice{i}"] for i in range(5)))]
    else:
        repo, path, cols, label_col, met = JA_TASKS.get(task, JA_TASKS["jsts"])
        ds = load_dataset("parquet", split="train", data_files=HF_PARQUET.format(repo, path))
        # an encoder or embedder ("base", "msmarco-ja") is scored on JSTS
        labels = list(ds[label_col]) if label_col else None
    n = min(limit, len(ds)) if limit else len(ds)
    a = list(ds[cols[0]])[:n]
    b = list(ds[cols[1]])[:n] if len(cols) > 1 else None
    if task == "jsnli":
        a, b = [unsegment(x) for x in a], [unsegment(x) for x in b]
    return a, b, (labels[:n] if labels else None), (met if labels else None), \
        (choices[:n] if choices else None)


def batches(n, size):
    for i in range(0, n, size):
        yield slice(i, min(n, i + size))


@torch.no_grad()
def run_encoder(model, tok, texts, mask_seed, batch_size, max_len, device):
    """(predictions, original tokens) at the masked positions: 15% of the real tokens."""
    rng = np.random.default_rng(mask_seed)
    special = set(tok.all_special_ids)
    preds, golds = [], []
    for sl in batches(len(texts), batch_size):
        enc = tok(texts[sl], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        ids = enc["input_ids"].clone()
        maskable = torch.tensor([[int(t) not in special for t in row] for row in ids.tolist()])
        chosen = torch.from_numpy(rng.random(ids.shape) < 0.15) & maskable
        golds.append(ids[chosen].numpy())
        ids[chosen] = tok.mask_token_id
        out = model(input_ids=ids.to(device), attention_mask=enc["attention_mask"].to(device))
        preds.append(out.logits.float().cpu()[chosen].argmax(-1).numpy())
    return np.concatenate(preds), np.concatenate(golds)


@torch.no_grad()
def run_hidden(model, tok, a, b, batch_size, max_len, device):
    """Mean-pooled last hidden state of every text (pairs are encoded separately)."""
    encoder = getattr(model, "encoder", model)       # the bare NexteraBERTv2 module
    out = []
    for texts in ([a] if b is None else [a, b]):
        rows = []
        for sl in batches(len(texts), batch_size):
            enc = tok(texts[sl], padding=True, truncation=True, max_length=max_len,
                      return_tensors="pt").to(device)
            hidden = encoder(enc["input_ids"], None, enc["attention_mask"])[0].float()
            rows.append(mean_pool(hidden, enc["attention_mask"]).cpu())
        out.append(torch.cat(rows))
    return out


@torch.no_grad()
def run_classifier(model, tok, a, b, task, batch_size, max_len, device, choices=None):
    logits = []
    for sl in batches(len(a), batch_size):
        if task == "multiple-choice":
            # one row per (question, candidate answer); without real candidates every
            # pair is a question with two (itself / the other text)
            cands = choices[sl] if choices else [[x, y] for x, y in zip(a[sl], b[sl])]
            width = len(cands[0])
            first = [x for x in a[sl] for _ in range(width)]
            second = [c for row in cands for c in row]
            enc = tok(first, second, padding=True, truncation=True, max_length=max_len,
                      return_tensors="pt")
            enc = {k: v.view(-1, width, v.shape[-1]).to(device) for k, v in enc.items()}
        else:
            enc = tok(a[sl], b[sl] if b else None, padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt").to(device)
        logits.append(model(**enc).logits.float().cpu())
    return torch.cat(logits)


def _rows(enc, runtime):
    """(token ids, segment ids or None) of each row of a padded batch, padding removed."""
    lens = enc["attention_mask"].sum(1).tolist()
    ids = [row[:n] for row, n in zip(enc["input_ids"].tolist(), lens)]
    types = None
    if runtime.n_token_types > 0 and "token_type_ids" in enc:
        types = [row[:n] for row, n in zip(enc["token_type_ids"].tolist(), lens)]
    return ids, types


def cpp_encoder(runtime, tok, texts, mask_seed, batch_size, max_len):
    """``run_encoder`` through the C++ runtime: the same masked positions, one text a pass."""
    rng = np.random.default_rng(mask_seed)
    special = set(tok.all_special_ids)
    preds, golds = [], []
    for sl in batches(len(texts), batch_size):
        enc = tok(texts[sl], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        ids = enc["input_ids"].clone()
        maskable = torch.tensor([[int(t) not in special for t in row] for row in ids.tolist()])
        chosen = torch.from_numpy(rng.random(ids.shape) < 0.15) & maskable
        golds.append(ids[chosen].numpy())
        ids[chosen] = tok.mask_token_id
        for row, pick, n in zip(ids.tolist(), chosen.tolist(), enc["attention_mask"].sum(1).tolist()):
            pos = [i for i in range(n) if pick[i]]
            if pos:
                preds.append(runtime.mlm_logits(row[:n], pos).argmax(-1))
    return np.concatenate(preds), np.concatenate(golds)


def cpp_hidden(runtime, tok, a, b, batch_size, max_len):
    out = []
    for texts in ([a] if b is None else [a, b]):
        rows = []
        for sl in batches(len(texts), batch_size):
            enc = tok(texts[sl], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            rows.append(torch.from_numpy(runtime.encode_ids(_rows(enc, runtime)[0], normalize=False)))
        out.append(torch.cat(rows))
    return out


def cpp_classifier(runtime, tok, a, b, task, batch_size, max_len, choices=None):
    logits = []
    for sl in batches(len(a), batch_size):
        width = 0
        if task == "multiple-choice":
            cands = choices[sl] if choices else [[x, y] for x, y in zip(a[sl], b[sl])]
            width = len(cands[0])
            enc = tok([x for x in a[sl] for _ in range(width)], [c for row in cands for c in row],
                      padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        else:
            enc = tok(a[sl], b[sl] if b else None, padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt")
        ids, types = _rows(enc, runtime)
        out = torch.from_numpy(runtime.logits_ids(ids, types))
        logits.append(out.view(-1, width) if width else out)
    return torch.cat(logits)


def cosine(x, y):
    return float(torch.nn.functional.cosine_similarity(x, y, dim=-1).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("repo", help="the Hub repo the files were converted from")
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--limit", type=int, default=1000, help="examples to evaluate (0: all)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--runtime", choices=("cpp", "torch"), default="cpp",
                    help="what runs the GGUF files: the C++ runtime (default) or PyTorch "
                         "holding the dequantized weights")
    ap.add_argument("--threads", type=int, default=0, help="C++ runtime threads (0: auto)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="device of the PyTorch reference (and of --runtime torch)")
    ap.add_argument("--tolerance", type=float, default=1e-3,
                    help="largest 1 - cosine allowed between the f32 file and the reference")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    import transformers
    name = args.repo.split("/")[-1]
    lang = "jaen" if "-JaEn-" in name else "en"
    task = name.rsplit("-", 1)[-1].lower()
    first = None
    rows, ref_out = [], None

    def evaluate(model, tok, kind, cls_task, cpp=False):
        a, b, labels, met, choices = load_pairs(lang, task, args.limit)
        bs, ml, dev = args.batch_size, args.max_len, args.device
        if kind == "encoder":
            texts = a + (b or [])
            if cpp:
                preds, golds = cpp_encoder(model, tok, texts, 0, bs, ml)
                (pooled,) = cpp_hidden(model, tok, texts, None, bs, ml)
            else:
                preds, golds = run_encoder(model, tok, texts, 0, bs, ml, dev)
                (pooled,) = run_hidden(model, tok, texts, None, bs, ml, dev)
            return {"pred": preds, "gold": golds, "vec": pooled, "metric": "mlm_top1"}
        if kind == "embedder":
            ea, eb = cpp_hidden(model, tok, a, b, bs, ml) if cpp else run_hidden(model, tok, a, b, bs, ml, dev)
            sims = torch.nn.functional.cosine_similarity(ea, eb).numpy()
            return {"vec": torch.cat([ea, eb]), "score": sims, "gold": labels, "metric": met}
        if cpp:
            logits = cpp_classifier(model, tok, a, b, cls_task, bs, ml, choices)
        else:
            logits = run_classifier(model, tok, a, b, cls_task, bs, ml, dev, choices)
        pred = logits.squeeze(-1).numpy() if logits.shape[-1] == 1 else logits.argmax(-1).numpy()
        return {"vec": logits, "pred": pred, "gold": labels, "metric": met,
                "regression": logits.shape[-1] == 1}

    def summarize(label, out, mib):
        row = {"file_type": label, "mib": mib, "n": int(len(out["vec"]))}
        if out.get("metric") == "mlm_top1":
            row["mlm_top1"] = float((out["pred"] == out["gold"]).mean())
            row["n"] = int(len(out["gold"]))
        elif out.get("metric"):
            values = out["score"] if "score" in out else out["pred"]
            row[out["metric"]] = metric(out["metric"], values, out["gold"])
        if ref_out is not None:
            if out.get("regression"):
                # one score per example: a cosine per row is always +-1, so compare
                # the scores across the examples instead (Pearson correlation)
                x, y = out["vec"].flatten().double(), ref_out["vec"].flatten().double()
                row["cosine"] = float(torch.nn.functional.cosine_similarity(
                    x - x.mean(), y - y.mean(), dim=0))
            else:
                row["cosine"] = cosine(out["vec"], ref_out["vec"])
            if "pred" in out and not out.get("regression"):
                row["agreement"] = float((out["pred"] == ref_out["pred"]).mean())
        return row

    for path in args.files:
        model, tok, meta = load_model(path, device=args.device)
        kind = meta[f"{ARCH}.kind"]
        cls_task = meta.get(f"{ARCH}.classifier.task")
        if ref_out is None:                         # the reference: the Hub checkpoint itself
            if kind == "embedder":
                ref = transformers.AutoModel.from_pretrained(args.repo, trust_remote_code=True)
            else:
                ref = type(model).from_pretrained(args.repo, trust_remote_code=True)
            ref_tok = transformers.AutoTokenizer.from_pretrained(args.repo)
            out = evaluate(ref.to(args.device).eval(), ref_tok, kind, cls_task)
            rows.append(summarize("PyTorch fp32", out, None))
            ref_out = out
            del ref
        if args.runtime == "cpp":
            from nexterabertv2_cpp import NexteraBERTv2
            del model
            # one runtime at a time: two thread pools in a process fight over the cores
            with NexteraBERTv2(path, n_threads=args.threads) as runtime:
                out = evaluate(runtime, tok, kind, cls_task, cpp=True)
            model = None
        else:
            out = evaluate(model, tok, kind, cls_task)
        row = summarize(file_type(meta), out, round(path.stat().st_size / 2**20, 1))
        rows.append(row)
        if first is None:
            first = row
        del model

    keys = [k for k in ("mlm_top1", "mcc", "acc", "f1", "spearman", "agreement", "cosine") if
            any(k in r for r in rows)]
    runs = "C++ runtime" if args.runtime == "cpp" else "PyTorch, dequantized weights"
    print(f"\n{args.repo}  ({rows[0].get('n', '?')} examples / masked positions; files run in: {runs})")
    print(f"{'file type':14s}{'MiB':>8s}" + "".join(f"{k:>12s}" for k in keys))
    for r in rows:
        mib = f"{r['mib']:.1f}" if r["mib"] else "-"
        print(f"{r['file_type']:14s}{mib:>8s}" +
              "".join(f"{r[k]:12.4f}" if k in r else f"{'-':>12s}" for k in keys))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"repo": args.repo, "runtime": args.runtime, "rows": rows}, indent=2), encoding="utf-8")
    f32 = [r for r in rows if r["file_type"] == "F32"]
    if f32 and 1 - f32[0]["cosine"] > args.tolerance:
        print(f"FAIL: the f32 file differs from the reference (cosine {f32[0]['cosine']:.6f})")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
