![NexteraBERT v2](assets/NexteraBERTv2_logo.webp)

# NexteraBERTv2.cpp

CPU inference of NexteraBERT v2 in C++ from quantized GGUF files, built on
[ggml](https://github.com/ggml-org/ggml) (the tensor library of llama.cpp). No
PyTorch is needed at run time, and a quantized file runs 2.3x to 5.0x faster than the
PyTorch fp32 model on the same CPU. It is the counterpart of
[NexteraBERT.cpp](https://github.com/Rikka-Botan/NexteraBERT.cpp) for the v2 models.

![CPU latency of NexteraBERTv2.cpp against PyTorch fp32](assets/speed.png)

NexteraBERT v2 is a fast, long-context bidirectional encoder. Each block has a token
mixer and a squared-ReLU MLP. The token mixers are:

- **MultiheadLily**: an input-dependent gating liquid mixer derived from liquid
  time-constant networks. Its cost is linear in input length.
- **Sliding-window attention**: attention within a 256-token window.
- **Full attention**: global attention with SSSMax (Stable Scalable-Softmax).
- **BGM2S**: a bidirectional grouped-query state-space mixer. Its cost is linear in
  input length.

This repository turns the v2 models on the Hugging Face Hub into quantized GGUF
files, runs them, and measures what each file type costs in accuracy:

| Step | Tool |
|---|---|
| Hugging Face checkpoint → float GGUF | `python/convert_hf_to_gguf.py` |
| float GGUF → quantized GGUF | `nexterabertv2-quantize` (C++, ggml) |
| run a GGUF file | `nexterabertv2-cli`, `python/nexterabertv2_cpp.py` (C API: `src/nexterabertv2.h`) |
| GGUF → PyTorch model | `python/nexterabert_v2_gguf.py` |
| accuracy of a file against the fp32 model | `python/verify.py` |
| latency against PyTorch, and the figures | `python/bench.py`, `python/plot_results.py` |
| every model on the Hub at once | `scripts/quantize_all.sh` / `python/quantize_all.py` |

All three kinds of v2 repository are covered: the pretrained encoders (with the
masked-LM head), the GLUE / JGLUE models (with the classifier and the label names),
and the MS MARCO sentence-embedding models (mean pooling).

llama.cpp itself does not know this architecture and cannot load the files; the
runtime in `src/nexterabertv2.cpp` runs them. It needs an x86-64 CPU with AVX2, and
uses AVX-VNNI when the CPU has it.

## Model family

English:

| Model | Parameters | Blocks | Width | Quantized files |
|---|---:|---:|---:|---|
| [NexteraBERTv2-extratiny](https://huggingface.co/RikkaBotan/NexteraBERTv2-extratiny) | 19.6M | 13 | 256 | [NexteraBERTv2-extratiny-gguf](https://huggingface.co/RikkaBotan/NexteraBERTv2-extratiny-gguf) |
| [NexteraBERTv2-tiny](https://huggingface.co/RikkaBotan/NexteraBERTv2-tiny) | 34.2M | 13 | 384 | [NexteraBERTv2-tiny-gguf](https://huggingface.co/RikkaBotan/NexteraBERTv2-tiny-gguf) |
| [NexteraBERTv2-small](https://huggingface.co/RikkaBotan/NexteraBERTv2-small) | 62.0M | 18 | 512 | [NexteraBERTv2-small-gguf](https://huggingface.co/RikkaBotan/NexteraBERTv2-small-gguf) |
| [NexteraBERTv2-base](https://huggingface.co/RikkaBotan/NexteraBERTv2-base) | 128.8M | 20 | 768 | [NexteraBERTv2-base-gguf](https://huggingface.co/RikkaBotan/NexteraBERTv2-base-gguf) |

Japanese-English:

| Model | Parameters | Blocks | Width | Quantized files |
|---|---:|---:|---:|---|
| [NexteraBERTv2-JaEn-extratiny](https://huggingface.co/RikkaBotan/NexteraBERTv2-JaEn-extratiny) | 31.5M | 13 | 256 | [NexteraBERTv2-JaEn-extratiny-gguf](https://huggingface.co/RikkaBotan/NexteraBERTv2-JaEn-extratiny-gguf) |
| [NexteraBERTv2-JaEn-tiny](https://huggingface.co/RikkaBotan/NexteraBERTv2-JaEn-tiny) | 52.1M | 13 | 384 | [NexteraBERTv2-JaEn-tiny-gguf](https://huggingface.co/RikkaBotan/NexteraBERTv2-JaEn-tiny-gguf) |
| [NexteraBERTv2-JaEn-small](https://huggingface.co/RikkaBotan/NexteraBERTv2-JaEn-small) | 85.8M | 18 | 512 | [NexteraBERTv2-JaEn-small-gguf](https://huggingface.co/RikkaBotan/NexteraBERTv2-JaEn-small-gguf) |
| [NexteraBERTv2-JaEn-base](https://huggingface.co/RikkaBotan/NexteraBERTv2-JaEn-base) | 164.5M | 20 | 768 | [NexteraBERTv2-JaEn-base-gguf](https://huggingface.co/RikkaBotan/NexteraBERTv2-JaEn-base-gguf) |

Every fine-tuned model has a quantized repository of the same name with `-gguf`
appended: the GLUE models (`-cola`, `-sst2`, `-mrpc`, `-stsb`, `-qqp`, `-mnli`,
`-qnli`, `-rte`), the JGLUE models (`-jcomqa`, `-jcola`, `-jnli`, `-jsick`, `-jsnli`,
`-kurte`, `-jsts`, `-livedoor`, `-toxicity`, `-marc_ja`, `-wrime`), and the
sentence-embedding models (`-msmarco`, `-msmarco-ja`).

## Speed

Milliseconds of one forward pass on a Core Ultra 7 265K (18 threads), tokenization
excluded, over real text cut to exactly the given number of tokens. The number under
each blue point is the speed-up of the Q4_K_M file over PyTorch 2.12 in fp32, which
is timed at the better of its default thread count and 8 threads. The figure above is
one sequence per pass; this one is eight:

![CPU latency with eight sequences per pass](assets/speed_batch8.png)

| Sequences per pass | Speed-up of Q4_K_M over PyTorch fp32 |
|---:|---|
| 1 | 2.3x to 5.0x |
| 8 | 2.0x to 3.5x |

The speed comes from the quantized linear layers, which run on an 8-bit integer
kernel. Every quantized type uses that kernel, so Q8_0 takes the same time as Q4_K_M:
the type chooses size and accuracy, not speed. An F32 file runs on float kernels and
is about as fast as PyTorch (0.65x to 2.3x); it is the reference for correctness.

The F32 file reproduces the PyTorch model in the runtime (cosine 1.0000). On 500
validation examples per model, Q8_0 stays within 0.4 points of the fp32 score and
Q4_K_M within 1.3 points. The measurements are in `results/runtime/`.

## Results

Each file is dequantized and run in the same PyTorch model as the original weights
(`verify.py --runtime torch`), so the only difference is the quantization of the
weights. Scores are multiplied by 100.

| Model | Metric | fp32 | Q8_0 | Q5_K_M | Q4_K_M |
|---|---|---:|---:|---:|---:|
| extratiny-sst2 | accuracy | 90.94 | 90.83 | 90.83 | 90.83 |
| extratiny-mnli | accuracy | 81.40 | 81.35 | 81.30 | 81.30 |
| small-mnli | accuracy | 86.90 | 86.85 | 86.80 | 86.85 |
| extratiny-msmarco | STS-B Spearman | 79.89 | 79.89 | 79.75 | 79.73 |
| JaEn-extratiny-jsts | JSTS Spearman | 84.49 | 84.48 | 84.58 | 84.19 |
| JaEn-extratiny-wrime | accuracy | 89.20 | 89.20 | 89.60 | 88.80 |
| JaEn-extratiny-jcomqa | accuracy | 75.60 | 75.40 | 74.00 | 75.20 |
| extratiny (encoder) | MLM top-1 | 38.12 | 37.93 | 38.02 | 36.63 |

The classifiers and the embedding models keep their score down to Q4_K_M. The
pretrained encoder loses about 1.5 points of masked-token accuracy at Q4_K_M and
stays within 0.3 points at Q5_K_M and above. The Japanese-English base encoder
shrinks from 634 MiB (F32) to 113 MiB (Q4_K_M); the English extratiny encoder from
78 MiB to 16 MiB.

## Quick start

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
pip install numpy safetensors gguf huggingface_hub tokenizers  # conversion, Python binding
pip install torch "transformers>=5.10" datasets scipy          # verify / bench

python python/convert_hf_to_gguf.py RikkaBotan/NexteraBERTv2-tiny \
    --outfile models/NexteraBERTv2-tiny-F32.gguf
build/bin/nexterabertv2-quantize models/NexteraBERTv2-tiny-F32.gguf \
    models/NexteraBERTv2-tiny-Q4_K_M.gguf Q4_K_M
python python/verify.py RikkaBotan/NexteraBERTv2-tiny \
    models/NexteraBERTv2-tiny-F32.gguf models/NexteraBERTv2-tiny-Q4_K_M.gguf
```

Run a file in the C++ runtime (the file carries its tokenizer and label names):

```python
import sys; sys.path.insert(0, "python")
from nexterabertv2_cpp import NexteraBERTv2

model = NexteraBERTv2("models/NexteraBERTv2-tiny-Q4_K_M.gguf")
embeddings = model.encode(["first text", "second text"])      # (2, 384), L2-normalised
print(model.fill_mask("The capital of France is [MASK]."))
```

A classifier file has `classify` and `logits`; `nexterabertv2-cli -m file.gguf --bench 512`
times a file without Python. To load a file into PyTorch instead (dequantized:
smaller on disk, not faster):

```python
from nexterabert_v2_gguf import load_model

model, tokenizer, meta = load_model("models/NexteraBERTv2-tiny-Q4_K_M.gguf")
```

`load_model` returns `AutoModelForMaskedLM` for an encoder, the task's
`AutoModelFor...` for a classifier, and `AutoModel` for an embedder (pool with
`mean_pool`). The model's Python code is fetched from the source repo named in the
file (`*.py` only); pass `code_dir=` to use a local copy.

## Quantizing everything (cloud)

```bash
git clone https://github.com/Rikka-Botan/NexteraBERTv2.cpp && cd NexteraBERTv2.cpp
export HF_TOKEN=...            # write access, to upload the -gguf repos
bash scripts/quantize_all.sh
```

The script builds the quantizer and the runtime, creates `.venv`, and for each of the 92 v2 repos
downloads the checkpoint, converts it, quantizes it to `F16 Q8_0 Q6_K Q5_K_M Q4_K_M`,
runs every file in the C++ runtime and compares it with the PyTorch fp32 model, writes a model card with that
table, and uploads everything to `<repo>-gguf` (private unless `PUBLIC=1`). A repo whose `-gguf` repo
is already complete is skipped, so an interrupted run can be started again. A file that
drifts too far from the fp32 model fails its repo, which is then not uploaded: a
classifier that agrees with the fp32 predictions on fewer than `MIN_AGREEMENT` (0.95)
of the examples, or an encoder, embedder or regression head whose cosine with the
fp32 output is below `MIN_COSINE` (0.97). Each model is checked on its own task's
validation data where that is on the Hub (GLUE, JSTS, JNLI, JSNLI, JCoLA, MARC-ja,
WRIME, JCommonsenseQA), otherwise on the closest of those. The summary is `results/quantize_all.json`.

| Variable | Default | |
|---|---|---|
| `ONLY` | | only repos whose name contains this, e.g. `JaEn-tiny` |
| `TYPES` | `F16 Q8_0 Q6_K Q5_K_M Q4_K_M` | file types besides F32 |
| `WORKERS` | 4 | repos processed at once |
| `VERIFY` | 1 | compare with fp32 (needs torch; 0 skips it) |
| `VERIFY_LIMIT` | 500 | validation examples per model |
| `MIN_AGREEMENT` / `MIN_COSINE` | 0.95 / 0.97 | thresholds of the comparison |
| `UPLOAD` | 1 | push `<repo>-gguf`; 0 keeps the files in `work/` with `--keep` |
| `PUBLIC` | 0 | create the repos public |
| `FORCE` | 0 | redo finished repos |
| `DEVICE` | cuda if available | device of the comparison |

Disk: one repo needs about 2.2x its fp32 size while it is processed (base: ~1.2 GB).

## File types

Only two-dimensional `.weight` tensors with both sides ≥ 32 are quantized (linear
layers and the embedding matrix; not the classifier). Norms, convolution kernels,
biases, and scalars stay f32. The `_M` presets keep the output projections
(`attn.c_proj`, `mlp.c_proj`), `attn.c_v`, and the head transforms at 6 bits (4 for
`Q3_K_M`). A K-type needs a row length that is a multiple of 256; other rows fall
back as in llama.cpp (Q4_K → Q5_0, Q5_K → Q5_1, Q6_K → Q8_0). The tiny models (width
384) and every `mlp.c_proj` row (width 2.25x) therefore use the fallback types.

`nexterabertv2-quantize in.gguf out.gguf TYPE [threads] [--tensor-type PATTERN=TYPE]`

## Accuracy in detail

Measured with `python/verify.py --runtime torch` on CPU in fp32. "Agreement" is the share of
predictions equal to the fp32 model's; "cosine" compares logits (classifier),
embeddings (embedder), or mean-pooled hidden states (encoder). WRIME and
JCommonsenseQA in the table above use 500 validation examples each.

<details>
<summary>Per-model tables</summary>

**NexteraBERTv2-extratiny** (1073 examples)

| File type | MiB | MLM top-1 | Agree. | Cosine |
|---|---:|---:|---:|---:|
| PyTorch fp32 | - | 38.12 | - | - |
| F32 | 78.2 | 38.12 | 100.00 | 1.0000 |
| Q8_0 | 23.7 | 37.93 | 98.60 | 0.9998 |
| Q6_K | 19.7 | 37.84 | 93.85 | 0.9980 |
| Q5_K_M | 17.6 | 38.02 | 91.99 | 0.9966 |
| Q4_K_M | 15.7 | 36.63 | 83.41 | 0.9909 |

**NexteraBERTv2-JaEn-extratiny-jnli** (1457 JSTS sentence pairs, no labels)

| File type | MiB | Agree. | Cosine |
|---|---:|---:|---:|
| PyTorch fp32 | - | - | - |
| F32 | 126.0 | 100.00 | 1.0000 |
| F16 | 66.2 | 100.00 | 1.0000 |
| Q8_0 | 38.2 | 100.00 | 1.0000 |
| Q6_K | 31.4 | 99.45 | 0.9997 |
| Q5_K_M | 27.8 | 99.38 | 0.9994 |
| Q4_K_M | 24.4 | 98.28 | 0.9965 |

**NexteraBERTv2-JaEn-extratiny-jsts** (1457 examples)

| File type | MiB | Spearman | Cosine |
|---|---:|---:|---:|
| PyTorch fp32 | - | 84.49 | - |
| F32 | 126.0 | 84.49 | 1.0000 |
| F16 | 66.2 | 84.49 | 1.0000 |
| Q8_0 | 38.2 | 84.48 | 1.0000 |
| Q6_K | 31.4 | 84.51 | 0.9999 |
| Q5_K_M | 27.8 | 84.58 | 0.9996 |
| Q4_K_M | 24.4 | 84.19 | 0.9982 |

**NexteraBERTv2-JaEn-extratiny-msmarco-ja** (2914 JSTS sentences)

| File type | MiB | Cosine |
|---|---:|---:|
| PyTorch fp32 | - | - |
| F32 | 125.8 | 1.0000 |
| F16 | 66.1 | 1.0000 |
| Q8_0 | 38.1 | 0.9999 |
| Q6_K | 31.3 | 0.9989 |
| Q5_K_M | 27.8 | 0.9975 |
| Q4_K_M | 24.4 | 0.9914 |

**NexteraBERTv2-extratiny-mnli** (2000 examples)

| File type | MiB | Acc. | Agree. | Cosine |
|---|---:|---:|---:|---:|
| PyTorch fp32 | - | 81.40 | - | - |
| F32 | 78.0 | 81.40 | 100.00 | 1.0000 |
| F16 | 40.9 | 81.40 | 99.95 | 1.0000 |
| Q8_0 | 23.6 | 81.35 | 99.95 | 1.0000 |
| Q6_K | 19.5 | 81.35 | 99.50 | 0.9996 |
| Q5_K_M | 17.4 | 81.30 | 99.00 | 0.9987 |
| Q4_K_M | 15.5 | 81.30 | 98.20 | 0.9952 |

**NexteraBERTv2-extratiny-msmarco** (3000 examples)

| File type | MiB | Spearman | Cosine |
|---|---:|---:|---:|
| PyTorch fp32 | - | 79.89 | - |
| F32 | 77.8 | 79.89 | 1.0000 |
| F16 | 40.8 | 79.89 | 1.0000 |
| Q8_0 | 23.5 | 79.89 | 0.9998 |
| Q6_K | 19.5 | 79.87 | 0.9983 |
| Q5_K_M | 17.4 | 79.75 | 0.9972 |
| Q4_K_M | 15.4 | 79.73 | 0.9924 |

**NexteraBERTv2-extratiny-sst2** (872 examples)

| File type | MiB | Acc. | Agree. | Cosine |
|---|---:|---:|---:|---:|
| PyTorch fp32 | - | 90.94 | - | - |
| F32 | 78.0 | 90.94 | 100.00 | 1.0000 |
| F16 | 40.9 | 90.94 | 100.00 | 1.0000 |
| Q8_0 | 23.6 | 90.83 | 99.89 | 0.9998 |
| Q6_K | 19.5 | 90.71 | 99.77 | 0.9992 |
| Q5_K_M | 17.4 | 90.83 | 99.66 | 0.9989 |
| Q4_K_M | 15.5 | 90.83 | 99.20 | 0.9910 |

**NexteraBERTv2-small-mnli** (2000 examples)

| File type | MiB | Acc. | Agree. | Cosine |
|---|---:|---:|---:|---:|
| PyTorch fp32 | - | 86.90 | - | - |
| F32 | 240.0 | 86.90 | 100.00 | 1.0000 |
| F16 | 122.3 | 86.90 | 100.00 | 1.0000 |
| Q8_0 | 67.1 | 86.85 | 99.80 | 1.0000 |
| Q6_K | 55.3 | 86.70 | 99.60 | 0.9998 |
| Q5_K_M | 49.6 | 86.80 | 99.30 | 0.9989 |
| Q4_K_M | 44.2 | 86.85 | 98.85 | 0.9976 |

</details>

## Tests of the conversion

`verify.py` exits with status 1 if the F32 file does not reproduce the Hub
checkpoint (1 − cosine > 1e-3). In every model checked the F32 file matched exactly
(cosine 1.0000, agreement 100%).

## Files

- `python/convert_hf_to_gguf.py`: Hugging Face checkpoint to float GGUF
- `tools/quantize.cpp`: the quantizer (`nexterabertv2-quantize`)
- `src/nexterabertv2.cpp`, `src/nexterabertv2.h`: the runtime and its C API
- `tools/cli.cpp`: `nexterabertv2-cli`
- `python/nexterabertv2_cpp.py`: Python binding of the runtime
- `python/nexterabert_v2_gguf.py`: loads a GGUF file into the PyTorch model
- `python/verify.py`: compares GGUF files with the fp32 model
- `python/bench.py`, `python/plot_results.py`: latency against PyTorch, and the figures
- `python/quantize_all.py`, `scripts/quantize_all.sh`: all models on the Hub at once
- `results/`: the measurements quoted above

## License

The code in this repository is MIT. ggml is MIT (© the ggml authors).

A quantized model keeps the license of the model it was made from. The pretrained
encoders are MIT. A fine-tuned model follows its fine-tuning data where that data
is non-commercial, no-derivatives, or share-alike (for example CC BY-NC 4.0 for the
MS MARCO models and CC BY-NC-ND 4.0 for the WRIME models); see the License section
of each model card.

## 🩵 About me 🩵

Japanese independent researcher having shy and pampered personality. Twin-tail hair is a charm point. Interested in nlp. Usually using python and C.

X(Twitter):
https://twitter.com/peony__snow

![RikkaBotan Logo](https://huggingface.co/RikkaBotan/NexteraBERT-Mezzoforte-220M-en/resolve/main/assets/RikkaBotan_Logo.png)
