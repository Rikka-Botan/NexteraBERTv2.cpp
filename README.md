# NexteraBERTv2.cpp

GGUF conversion and quantization for [NexteraBERT v2](https://huggingface.co/RikkaBotan/NexteraBERTv2-base),
built on [ggml](https://github.com/ggml-org/ggml) (the tensor library of llama.cpp).
The counterpart of [NexteraBERT.cpp](https://github.com/Rikka-Botan/NexteraBERT.cpp) for the v2 models.

| Step | Tool |
|---|---|
| Hugging Face checkpoint → float GGUF | `python/convert_hf_to_gguf.py` |
| float GGUF → quantized GGUF | `nexterabertv2-quantize` (C++, ggml) |
| GGUF → PyTorch model | `python/nexterabert_v2_gguf.py` |
| accuracy of a file against the fp32 model | `python/verify.py` |
| every model on the Hub at once | `scripts/quantize_all.sh` / `python/quantize_all.py` |

All three kinds of v2 repo are covered: the pretrained encoders (with the masked-LM
head), the GLUE / JGLUE models (with the classifier and the label names), and the
MS MARCO sentence-embedding models (mean pooling).

> **Scope.** This repository makes and checks the files. It does not contain a C++
> inference runtime for the v2 mixers (BGM2S, MUDD, the exclusive gate), so the
> files are run through the PyTorch model, which dequantizes them on load: they are
> smaller on disk, not faster. llama.cpp itself does not know this architecture and
> cannot load them.

## Quick start

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
pip install numpy safetensors gguf huggingface_hub            # conversion
pip install torch "transformers>=5.10" datasets scipy          # loading / verify

python python/convert_hf_to_gguf.py RikkaBotan/NexteraBERTv2-tiny \
    --outfile models/NexteraBERTv2-tiny-F32.gguf
build/bin/nexterabertv2-quantize models/NexteraBERTv2-tiny-F32.gguf \
    models/NexteraBERTv2-tiny-Q4_K_M.gguf Q4_K_M
python python/verify.py RikkaBotan/NexteraBERTv2-tiny \
    models/NexteraBERTv2-tiny-F32.gguf models/NexteraBERTv2-tiny-Q4_K_M.gguf
```

```python
import sys; sys.path.insert(0, "python")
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
export HF_TOKEN=...            # write access; the source repos are private
bash scripts/quantize_all.sh
```

The script builds the quantizer, creates `.venv`, and for each of the 92 v2 repos
downloads the checkpoint, converts it, quantizes it to `F16 Q8_0 Q6_K Q5_K_M Q4_K_M`,
compares every file with the PyTorch fp32 model, writes a model card with that
table, and uploads everything to `<repo>-gguf` (private). A repo whose `-gguf` repo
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

## Accuracy

Measured with `python/verify.py`: each file is dequantized and run in the same
PyTorch model as the original weights, on CPU in fp32. "Agreement" is the share of
predictions equal to the fp32 model's; "cosine" compares logits (classifier),
embeddings (embedder), or mean-pooled hidden states (encoder).

**NexteraBERTv2-extratiny** (1073 examples)

| File type | MiB | MLM top-1 | Agree. | Cosine |
|---|---:|---:|---:|---:|
| PyTorch fp32 | - | 38.12 | - | - |
| F32 | 78.2 | 38.12 | 100.00 | 1.0000 |
| Q8_0 | 23.7 | 37.93 | 98.60 | 0.9998 |
| Q6_K | 19.7 | 37.84 | 93.85 | 0.9980 |
| Q5_K_M | 17.6 | 38.02 | 91.99 | 0.9966 |
| Q4_K_M | 15.7 | 36.63 | 83.41 | 0.9909 |

**NexteraBERTv2-JaEn-extratiny-jnli** (1457 examples)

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

**NexteraBERTv2-JaEn-extratiny-msmarco-ja** (2914 examples)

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

## Tests of the conversion

`verify.py` exits with status 1 if the F32 file does not reproduce the Hub
checkpoint (1 − cosine > 1e-3). In every model checked the F32 file matched exactly
(cosine 1.0000, agreement 100%).

## License

MIT. ggml is MIT (© the ggml authors).
