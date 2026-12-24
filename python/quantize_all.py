#!/usr/bin/env python3
"""Convert and quantize every NexteraBERT v2 model on the Hub, and upload the files.

    python python/quantize_all.py                      # convert + quantize into work/
    python python/quantize_all.py --upload             # ... and push <repo>-gguf
    python python/quantize_all.py --only JaEn-tiny --verify --upload
    python python/quantize_all.py --workers 8 --types Q8_0 Q4_K_M --upload
    python python/quantize_all.py --cards_only --upload   # only rewrite the model cards

For each source repo (the pretrained encoders, the GLUE / JGLUE models and the
MS MARCO embedders of ``--owner``):

  1. download config, weights and tokenizer                (work/<name>/src)
  2. convert to <name>-F32.gguf                            (python/convert_hf_to_gguf.py)
  3. quantize to each of --types                           (nexterabertv2-quantize)
  4. with --verify: run every file in the C++ runtime and compare it with the PyTorch
     fp32 model (python/verify.py; --verify_runtime torch dequantizes into PyTorch instead);
     the table goes on the card, and a file whose cosine with the reference falls
     below --min_cosine marks the repo as failed (it is not uploaded)
  5. write the model card
  6. with --upload: create <owner>/<name>-gguf (private unless --public) and upload
  7. delete the work directory (unless --keep)

A repo whose -gguf repo already holds every requested file is skipped (--force
redoes it), so an interrupted run can simply be started again. The summary is written
to results/quantize_all.json; the exit status is 1 if any repo failed.

Needs the quantizer and the runtime built first:  cmake -B build && cmake --build build --config Release -j
The Hub token is read from the environment (HF_TOKEN) or the cached login.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

# "-gguf" repos are the quantized copies NexteraBERTv2.cpp uploads, not sources
NAME = re.compile(r"NexteraBERTv2-(JaEn-)?(extratiny|tiny|small|base)(?:-(?!gguf$)(.+?))?(?<!-gguf)")
DEFAULT_TYPES = ["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"]
TYPE_NOTES = {
    "F32": "unquantized", "F16": "half precision",
    "Q8_0": "8-bit", "Q6_K": "6-bit", "Q5_K_M": "5-bit, output projections at 6-bit",
    "Q5_K_S": "5-bit", "Q5_0": "5-bit, uniform blocks",
    "Q4_K_M": "4-bit, output projections at 6-bit", "Q4_K_S": "4-bit",
    "Q4_0": "4-bit, uniform blocks", "Q3_K_M": "3-bit, output projections at 4-bit",
}
ABOUT = """## 🩵 About me 🩵

Japanese independent researcher having shy and pampered personality. Twin-tail hair is a charm point. Interested in nlp. Usually using python and C.

X(Twitter):
https://twitter.com/peony__snow

![RikkaBotan Logo](https://huggingface.co/RikkaBotan/NexteraBERT-Mezzoforte-220M-en/resolve/main/assets/RikkaBotan_Logo.png)
"""
METRIC_TITLES = {"mlm_top1": "MLM top-1", "mcc": "MCC", "acc": "Accuracy", "f1": "F1",
                 "spearman": "Spearman", "agreement": "Agreement with fp32",
                 "cosine": "Cosine with fp32"}


def quantizer_path(arg):
    if arg:
        return Path(arg)
    for name in ("nexterabertv2-quantize.exe", "nexterabertv2-quantize"):
        p = ROOT / "build" / "bin" / name
        if p.exists():
            return p
    raise SystemExit("nexterabertv2-quantize is not built: run\n"
                     "  cmake -B build && cmake --build build --config Release -j")


def model_card(repo, lang, kind, task, files, verify_rows, code_url, license="mit", runtime="cpp"):
    name = repo.split("/")[-1]
    pipeline = {"encoder": "fill-mask", "embedder": "sentence-similarity"}.get(kind, "text-classification")
    languages = "  - ja\n  - en" if lang == "jaen" else "  - en"
    what = {"encoder": "a pretrained encoder with its masked-LM head",
            "embedder": "a sentence-embedding model (mean pooling)",
            "classifier": f"a fine-tuned {task} model"}[kind]
    rows = "\n".join(f"| `{f}` | {t} | {TYPE_NOTES.get(t, '')} | {mib:.1f} MiB |" for f, t, mib in files)
    example = next((f for f, t, _ in files if t == "Q4_K_M"), files[-1][0])
    accuracy = ""
    if verify_rows:
        keys = [k for k in METRIC_TITLES if any(k in r for r in verify_rows)]
        head = "| File type | " + " | ".join(METRIC_TITLES[k] for k in keys) + " |"
        sep = "|---|" + "---:|" * len(keys)
        body = "\n".join("| " + r["file_type"] + " | " + " | ".join(
            (f"{100 * r[k]:.2f}" if k != "cosine" else f"{r[k]:.4f}") if k in r else "-"
            for k in keys) + " |" for r in verify_rows)
        n = verify_rows[0].get("n", "?")
        ran = ("Each file is run by the C++ runtime of NexteraBERTv2.cpp (int8 arithmetic for the\n"
               "quantized types) and compared with the original weights in PyTorch."
               if runtime == "cpp" else
               "Each file is dequantized and run in the same PyTorch model as the original weights,\n"
               "so the only difference is the quantization of the weights. The C++ runtime also\n"
               "quantizes the activations of the quantized types to 8 bits: on the models checked,\n"
               "Q8_0 stayed within 0.4 points of fp32 and Q4_K_M within 1.3.")
        accuracy = f"""## Accuracy against the fp32 model

{ran} Scores other than the cosine are
multiplied by 100; {n} validation examples (masked positions for an encoder).

{head}
{sep}
{body}

"""
    usage = {
        "encoder": """print(model.fill_mask("The capital of France is [MASK]."))   # top candidates per mask
embeddings = model.encode(["first text", "second text"])      # mean-pooled, L2-normalised""",
        "embedder": """embeddings = model.encode(["first text", "second text"])      # L2-normalised
print(embeddings @ embeddings.T)""",
        "classifier": """print(model.logits("first sentence", "second sentence (or omit)"))""",
    }[kind]
    if task == "multiple-choice":
        usage = 'print(model.choose("question", ["first choice", "second choice", "third choice"]))   # probabilities'
    return f"""---
license: {license}
language:
{languages}
base_model: {repo}
base_model_relation: quantized
library_name: gguf
pipeline_tag: {pipeline}
tags:
  - nexterabert_v2
  - encoder
  - gguf
  - quantized
---

# {name}-gguf

Quantized GGUF files of [{repo}](https://huggingface.co/{repo}), {what}, made with
[NexteraBERTv2.cpp]({code_url}).

Each file is self-contained: it holds the weights, the hyperparameters, the tokenizer,
and the head of the model. The files use the GGUF container and ggml's quantization
formats (the ones llama.cpp uses), but llama.cpp does not know this architecture, so
they do not load in `llama-server` or `llama-embedding`. They run on the CPU with the
C++ runtime of NexteraBERTv2.cpp (`nexterabertv2-cli`, or its Python binding): no
PyTorch is needed, and the quantized types run on an int8 kernel.

## Files

| File | Type | Weights | Size |
|---|---|---|---:|
{rows}

Only the two-dimensional weights of the linear layers and the embedding matrix are
quantized. Norms, convolution kernels, biases, and the other small tensors stay in
32-bit floats. A K-type needs rows of a multiple of 256 weights; other rows use the
nearest uniform type (the rule of llama.cpp).

{accuracy}## Speed

![Latency of the C++ runtime and PyTorch]({code_url}/raw/main/assets/speed.png)

CPU latency of one sequence (Core Ultra 7 265K, 18 threads), measured on the English
extratiny / small / base encoders. Q4_K_M in the C++ runtime is 2.3x to 5.0x faster than
the PyTorch fp32 model (2.0x to 3.5x for a batch of 8). Every quantized type runs at the
same speed, because they share the int8 kernel; the type only changes size and accuracy.

## Usage

Build NexteraBERTv2.cpp (`cmake -B build && cmake --build build --config Release -j`), then:

```python
from huggingface_hub import hf_hub_download
from nexterabertv2_cpp import NexteraBERTv2    # python/ of NexteraBERTv2.cpp

model = NexteraBERTv2(hf_hub_download("{repo}-gguf", "{example}"))
{usage}
```

`python/nexterabert_v2_gguf.py` of the same repository loads a file into the PyTorch
model instead (dequantized: smaller on disk, not faster).

## License

The same as [{repo}](https://huggingface.co/{repo}) (`{license}`): quantizing the
weights does not change their terms. See that card for the reason.

{ABOUT}"""


def refresh_card(target, args, api):
    """Rewrite the card of an uploaded -gguf repo from what the repo holds (no conversion)."""
    from huggingface_hub import hf_hub_download
    repo = target[:-len("-gguf")]
    name = repo.split("/")[-1]
    result = {"repo": repo, "target": target, "status": "ok", "files": []}
    try:
        info = api.model_info(target, files_metadata=True)
        sizes = {s.rfilename: s.size for s in info.siblings if s.rfilename.endswith(".gguf")}
        order = ["F32", *DEFAULT_TYPES]
        files = sorted(((f, f[len(name) + 1:-len(".gguf")], n / 2**20) for f, n in sizes.items()),
                       key=lambda x: order.index(x[1]) if x[1] in order else len(order))
        old = Path(hf_hub_download(target, "README.md", force_download=True)).read_text(encoding="utf-8")
        tag = re.search(r"^pipeline_tag: (.+)$", old, re.M).group(1).strip()
        kind = {"fill-mask": "encoder", "sentence-similarity": "embedder"}.get(tag, "classifier")
        task = re.search(r"a fine-tuned (.+?) model", old)
        rows, runtime = None, "torch"
        if "verify.json" in {s.rfilename for s in info.siblings}:
            report = json.loads(Path(hf_hub_download(target, "verify.json", force_download=True))
                                .read_text(encoding="utf-8"))
            rows, runtime = report["rows"], report.get("runtime", "torch")
        card = model_card(repo, "jaen" if NAME.fullmatch(name).group(1) else "en", kind,
                          task.group(1) if task else "", files, rows, args.code_url,
                          source_license(api, repo), runtime)
        out = Path(args.work_dir) / "cards" / f"{name}-gguf.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(card, encoding="utf-8")
        if args.upload and card != old:
            api.upload_file(path_or_fileobj=str(out), path_in_repo="README.md", repo_id=target,
                            commit_message="Update the model card")
            result["uploaded"] = True
        elif args.upload:
            result["status"] = "skipped (card unchanged)"
    except Exception as e:
        result["status"] = f"FAILED: {type(e).__name__}: {e}"
        result["trace"] = traceback.format_exc()
    return result


def source_license(api, repo):
    """The licence of the source repo's card: the quantized copy keeps it."""
    data = api.model_info(repo).card_data
    value = (data.get("license") if data else None) or "mit"
    return value[0] if isinstance(value, list) else value


def process(repo, args, api, quantizer):
    name = repo.split("/")[-1]
    m = NAME.fullmatch(name)
    lang = "jaen" if m.group(1) else "en"
    target = f"{repo}-gguf"
    wanted = [f"{name}-{t}.gguf" for t in ["F32", *args.types]]
    result = {"repo": repo, "target": target, "status": "ok", "files": []}
    start = time.time()

    if args.upload and not args.force:
        try:
            have = {s.rfilename for s in api.model_info(target).siblings}
            if set(wanted) <= have and "README.md" in have:
                result["status"] = "skipped (already uploaded)"
                return result
        except Exception:                                    # no such repo yet
            pass

    from convert_hf_to_gguf import SOURCE_FILES, convert
    from huggingface_hub import snapshot_download
    work = Path(args.work_dir) / name
    out = work / "gguf"
    out.mkdir(parents=True, exist_ok=True)
    try:
        src = snapshot_download(repo, allow_patterns=SOURCE_FILES, local_dir=work / "src")
        f32 = out / f"{name}-F32.gguf"
        info = convert(src, f32, source_repo=repo)
        kind, task = info["kind"], info["task"]
        files = [(f32.name, "F32", f32.stat().st_size / 2**20)]
        for t in args.types:
            dst = out / f"{name}-{t}.gguf"
            subprocess.run([str(quantizer), str(f32), str(dst), t, str(args.threads)],
                           check=True, stdout=subprocess.DEVNULL)
            files.append((dst.name, t, dst.stat().st_size / 2**20))
        result["files"] = [{"file": f, "type": t, "mib": round(s, 1)} for f, t, s in files]

        rows = None
        if args.verify:
            report = out / "verify.json"
            cmd = [sys.executable, str(ROOT / "python" / "verify.py"), repo,
                   *[str(out / f) for f, _, _ in files], "--limit", str(args.verify_limit),
                   "--runtime", args.verify_runtime, "--output", str(report),
                   # the repos of a run share the cores: one runtime thread pool each
                   "--threads", str(max(1, (os.cpu_count() or 4) // max(1, args.workers)))]
            if args.device:
                cmd += ["--device", args.device]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace")
            (Path(args.work_dir) / f"{name}.verify.log").write_text(proc.stdout, encoding="utf-8")
            if proc.returncode != 0:
                # the last lines hold the Python error (or verify's own FAIL line)
                tail = [ln for ln in proc.stdout.splitlines() if ln.strip()][-3:]
                raise RuntimeError("verify.py failed: " + " | ".join(tail)[-600:]
                                   + f"  (full log: {args.work_dir}/{name}.verify.log)")
            rows = json.loads(report.read_text(encoding="utf-8"))["rows"]
            result["verify"] = rows
            # A classifier is judged by how often it decides as the fp32 model does: the
            # cosine of two or three logits swings on any example near the boundary.
            # Regression heads, embedders and encoders are judged by the cosine.
            by_agreement = kind == "classifier" and all("agreement" in r for r in rows[1:])
            key, floor = ("agreement", args.min_agreement) if by_agreement else ("cosine", args.min_cosine)
            low = [f"{r['file_type']} ({r[key]:.4f})" for r in rows[1:] if r.get(key, 1.0) < floor]
            if low:
                raise RuntimeError(f"{key} with fp32 below {floor}: {low}")

        (out / "README.md").write_text(
            model_card(repo, lang, kind, task, files, rows, args.code_url,
                       source_license(api, repo), args.verify_runtime), encoding="utf-8")
        if args.upload:
            api.create_repo(target, repo_type="model", private=not args.public, exist_ok=True)
            api.upload_folder(repo_id=target, folder_path=str(out),
                              commit_message="Add GGUF files",
                              allow_patterns=["*.gguf", "README.md", "verify.json"])
            result["uploaded"] = True
    except Exception as e:                                   # keep the other repos going
        result["status"] = f"FAILED: {type(e).__name__}: {e}"
        result["trace"] = traceback.format_exc()
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
    result["seconds"] = round(time.time() - start, 1)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--owner", default="RikkaBotan")
    ap.add_argument("--only", default=None, help="substring a repo name must contain")
    ap.add_argument("--types", nargs="+", default=DEFAULT_TYPES,
                    help=f"file types besides F32 (default: {' '.join(DEFAULT_TYPES)})")
    ap.add_argument("--workers", type=int, default=4, help="repos processed at once")
    ap.add_argument("--threads", type=int, default=0, help="threads of one quantizer (0: all cores)")
    ap.add_argument("--work_dir", default=str(ROOT / "work"))
    ap.add_argument("--quantize_bin", default=None)
    ap.add_argument("--verify", action="store_true",
                    help="compare every file with the fp32 model (downloads the validation data)")
    ap.add_argument("--verify_limit", type=int, default=500)
    ap.add_argument("--verify_runtime", choices=("cpp", "torch"), default="cpp",
                    help="what runs the files in --verify: the C++ runtime (default) or "
                         "PyTorch holding the dequantized weights")
    ap.add_argument("--min_cosine", type=float, default=0.97,
                    help="with --verify: a file below this cosine fails its repo "
                         "(encoders, embedders, regression heads)")
    ap.add_argument("--min_agreement", type=float, default=0.95,
                    help="with --verify: a classifier file that agrees with the fp32 "
                         "predictions less often than this fails its repo")
    ap.add_argument("--device", default=None, help="device of --verify (default: cuda if available)")
    ap.add_argument("--cards_only", action="store_true",
                    help="only rewrite the model cards of the uploaded -gguf repos into "
                         "work/cards (no conversion); with --upload, push them")
    ap.add_argument("--upload", action="store_true", help="push <repo>-gguf to the Hub")
    ap.add_argument("--public", action="store_true", help="create the repos public (default: private)")
    ap.add_argument("--force", action="store_true", help="redo repos that are already uploaded")
    ap.add_argument("--keep", action="store_true", help="keep work/<name> after a repo is done")
    ap.add_argument("--code_url", default="https://github.com/Rikka-Botan/NexteraBERTv2.cpp")
    ap.add_argument("--output", default=str(ROOT / "results" / "quantize_all.json"))
    args = ap.parse_args()

    from huggingface_hub import HfApi
    api = HfApi()
    quantizer = None if args.cards_only else quantizer_path(args.quantize_bin)
    repos = sorted(m.id for m in api.list_models(author=args.owner, search="NexteraBERTv2")
                   if NAME.fullmatch(m.id.split("/")[-1])
                   and (not args.only or args.only in m.id))
    print(f"{len(repos)} repo(s), types F32 {' '.join(args.types)}, "
          f"{'upload' if args.upload else 'no upload'}", flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(refresh_card, f"{r}-gguf", args, api) if args.cards_only
                   else pool.submit(process, r, args, api, quantizer) for r in repos]
        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            results.append(r)
            size = ", ".join(f"{f['type']} {f['mib']}" for f in r["files"])
            print(f"[{i}/{len(repos)}] {r['repo']}: {r['status']} ({r.get('seconds', 0)}s) {size}",
                  flush=True)
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(sorted(results, key=lambda x: x["repo"]),
                                                    indent=2, ensure_ascii=False), encoding="utf-8")
    failed = [r for r in results if r["status"].startswith("FAILED")]
    print(f"\n{len(results) - len(failed)}/{len(results)} repos done -> {args.output}")
    for r in failed:
        print(f"  {r['repo']}: {r['status']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
