// nexterabertv2.cpp -- GGUF inference for NexteraBERT v2 on top of ggml.
//
// ggml supplies the GGUF reader, the quantized block formats, the graph
// allocator and the thread pool. Everything specific to this architecture is a
// custom op in this file:
//
//   * row ops    RMSNorm, relu^2, depthwise convolutions, the MultiheadLily
//                state update, DyT + RoPE, the exclusive output gate, the MUDD
//                mixes. Each one produces a whole activation row in a single
//                pass and can write it either as f32 or already quantized for
//                the next linear layer.
//   * attention  grouped-query, optionally banded (swa), per document.
//   * BGM2S      the bidirectional state-space scan, as a two-way recurrence.
//   * linear     quantized files run their nn.Linear layers on an int8 GEMM
//                (AVX-VNNI / AVX2); float files, and builds without that kernel,
//                use ggml's mul_mat on the file's own block format.
//
// On top of the encoder sit the heads a file may carry: the masked-LM head, the
// pooler (mean pooling + transform) and a classifier over either the pooled
// vector (sequence classification, multiple choice) or every token (token
// classification, question answering).
//
// A forward pass takes any number of sequences and runs them *unpadded*: the
// rows of all sequences are concatenated into one (n_embd, N) activation and
// the position-mixing ops stop at sequence boundaries. This is exactly the
// model applied to each sequence alone.

#include "nexterabertv2.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#define NEXTERA_AVX2 1
#endif

// int8 GEMM (see "int8 linear layers" below). u8 activations x s8 weights:
// one vpdpbusd per 32 products with VNNI; without it, vpmaddubsw would
// saturate on 8-bit activations, so they are quantized to 7 bits instead.
#if defined(NEXTERA_AVX2)
#  define NEXTERA_INT8 1
#  if defined(__AVXVNNI__)
#    define NEXTERA_DPBUSD(acc, x, w) _mm256_dpbusd_avx_epi32(acc, x, w)
#    define NEXTERA_INT8_NAME "AVX-VNNI"
#    define NEXTERA_ACT_MAX 127
#  elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
#    define NEXTERA_DPBUSD(acc, x, w) _mm256_dpbusd_epi32(acc, x, w)
#    define NEXTERA_INT8_NAME "AVX512-VNNI"
#    define NEXTERA_ACT_MAX 127
#  else
#    define NEXTERA_DPBUSD(acc, x, w) \
        _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), _mm256_set1_epi16(1)))
#    define NEXTERA_INT8_NAME "AVX2"
#    define NEXTERA_ACT_MAX 63
#  endif
#  define NEXTERA_ACT_OFF (NEXTERA_ACT_MAX + 1)
#endif

namespace {

// ---------------------------------------------------------------------------
// small SIMD kernels
// ---------------------------------------------------------------------------

#if defined(NEXTERA_AVX2)

// exp(x), Cephes-style: ~1e-7 relative error over the clamped range.
inline __m256 exp256(__m256 x) {
    x = _mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f));
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.3f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    const __m256 z = _mm256_mul_ps(x, x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, z, _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
    const __m256i e = _mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

// tanh(x): (1 - e^-2|x|) / (1 + e^-2|x|) with the sign restored, and the odd
// Taylor series near 0 where that quotient would lose relative precision.
inline __m256 tanh256(__m256 x) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 ax   = _mm256_andnot_ps(sign, x);
    const __m256 t    = exp256(_mm256_mul_ps(ax, _mm256_set1_ps(-2.0f)));
    const __m256 one  = _mm256_set1_ps(1.0f);
    __m256 big = _mm256_div_ps(_mm256_sub_ps(one, t), _mm256_add_ps(one, t));
    big = _mm256_or_ps(big, _mm256_and_ps(sign, x));
    const __m256 x2 = _mm256_mul_ps(x, x);
    __m256 p = _mm256_set1_ps(-17.0f / 315.0f);
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(2.0f / 15.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-1.0f / 3.0f));
    p = _mm256_fmadd_ps(p, x2, one);
    const __m256 small = _mm256_mul_ps(p, x);
    return _mm256_blendv_ps(big, small, _mm256_cmp_ps(ax, _mm256_set1_ps(0.1f), _CMP_LT_OQ));
}

inline __m256 sigmoid256(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_div_ps(one, _mm256_add_ps(one, exp256(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}

inline float hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

#endif // NEXTERA_AVX2

inline float dot_f32(const float * a, const float * b, int n) {
    int i = 0;
    float s = 0.0f;
#if defined(NEXTERA_AVX2)
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    }
    s = hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
#endif
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

// y[i] += w * x[i]
inline void axpy_f32(float * y, float w, const float * x, int n) {
    int i = 0;
#if defined(NEXTERA_AVX2)
    const __m256 vw = _mm256_set1_ps(w);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
#endif
    for (; i < n; ++i) y[i] += w * x[i];
}

// y[i] += a[i] * b[i]
inline void addmul_f32(float * y, const float * a, const float * b, int n) {
    int i = 0;
#if defined(NEXTERA_AVX2)
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i),
                                                _mm256_loadu_ps(y + i)));
    }
#endif
    for (; i < n; ++i) y[i] += a[i] * b[i];
}

// In-place softmax weights (un-normalised): s[i] = exp(s[i] - max); returns the sum.
inline float softmax_exp(float * s, int n) {
    float m = s[0];
    for (int i = 1; i < n; ++i) m = std::max(m, s[i]);
    int i = 0;
    float sum = 0.0f;
#if defined(NEXTERA_AVX2)
    const __m256 vm = _mm256_set1_ps(m);
    __m256 vs = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 e = exp256(_mm256_sub_ps(_mm256_loadu_ps(s + i), vm));
        _mm256_storeu_ps(s + i, e);
        vs = _mm256_add_ps(vs, e);
    }
    sum = hsum256(vs);
#endif
    for (; i < n; ++i) {
        s[i] = std::exp(s[i] - m);
        sum += s[i];
    }
    return sum;
}

// ---------------------------------------------------------------------------
// model
// ---------------------------------------------------------------------------

enum mixer_type { MIX_LILY, MIX_SWA, MIX_ATTN, MIX_BGM };
// Output gate of the "attn" mixer (swa always uses the exclusive one).
enum gate_type { GATE_EXCLUSIVE, GATE_HEAD, GATE_XSA, GATE_SIGMOID, GATE_NONE };
enum ssmax_mode { SSMAX_SSSMAX, SSMAX_SSMAX, SSMAX_NONE };
// What the classifier reads: the pooled vector (one row of logits per sequence)
// or the transformed hidden states (one row per token).
enum cls_task { CLS_NONE, CLS_SEQUENCE, CLS_CHOICE, CLS_TOKEN, CLS_QA };
const float MUDD_VALUE_SCALE = 1.15f;
const char * const CLS_NAMES[] = {
    "", "sequence-classification", "multiple-choice", "token-classification", "question-answering",
};

struct hparams {
    int32_t n_vocab = 0, n_embd = 0, n_layer = 0, n_inter = 0;
    int32_t n_head = 0, n_kv_head = 0, head_dim = 0;
    int32_t swa_window = 0;
    int32_t ntk_train_len = 0;
    gate_type attn_gate = GATE_EXCLUSIVE;
    bool    gate_sigmoid = true;       // sigmoid(g1) (false: g1 as is, older checkpoints)
    bool    qk_dyt = true;             // Separable DyT on the queries / keys of "attn"
    float   rope_base = 100000.0f, swa_rope_base = 10000.0f;
    float   ssmax_base = 0.1f, rms_eps = 1e-8f, ln_eps = 1e-5f;
    ssmax_mode ssmax = SSMAX_SSSMAX;
    std::vector<mixer_type> block_types;
    // MUDD sites: after block `layer`, mix the hidden states `sources` (-1: the
    // embedding output, i: block i's output) into the residual stream and, with
    // two ways, into the value projection of the next block.
    struct mudd_site { int32_t layer = 0, n_way = 1; std::vector<int32_t> sources; };
    std::vector<mudd_site> mudd;
    int32_t cls_id = -1, sep_id = -1, pad_id = -1, mask_id = -1;
    bool    has_mlm = false, has_pooler = false;
    int32_t n_types = 0;               // rows of the segment embedding (0: none in the file)
    cls_task cls = CLS_NONE;
    int32_t n_labels = 0;
    std::vector<std::string> labels;   // id2label, may be empty
};

// Row layout of a batch of unpadded sequences ("documents").
struct layout {
    std::vector<int32_t> start, len;   // per document
    std::vector<int32_t> doc;          // per row
    int32_t total = 0;

    void build(const int32_t * lengths, int32_t n) {
        start.resize(n);
        len.assign(lengths, lengths + n);
        total = 0;
        for (int i = 0; i < n; ++i) { start[i] = total; total += len[i]; }
        doc.resize(total);
        for (int i = 0; i < n; ++i) std::fill(doc.begin() + start[i], doc.begin() + start[i] + len[i], i);
    }
};

struct rope_table {
    int32_t n_pos = 0;
    float   base  = 0.0f;
    std::vector<float> cos, sin;       // n_pos * head_dim/2
};

// A linear layer's weight re-laid out for the int8 GEMM: s8 values with one
// float scale per (output row, block of I8_BLOCK inputs).
const int I8_BLOCK = 256;

struct i8_weight {
    int32_t n_in = 0, n_out = 0, n_blk = 0;
    int32_t n_pad = 0;            // n_out rounded up to 4: the rows stored (zeros past n_out)
    std::vector<int8_t>  w;       // n_pad * n_in, row-major
    std::vector<float>   scale;   // n_blk * n_pad
    std::vector<int32_t> off;     // n_blk * n_pad: -ACT_OFF * sum of the block's weights
};

// Wall time per kind of custom op (measured on thread 0), for --profile.
enum prof_kind { PROF_LINEAR, PROF_ATTN, PROF_SCAN, PROF_ROWS, PROF_COUNT };
const char * const PROF_NAMES[PROF_COUNT] = {
    "int8 linear", "attention", "bgm2s scan", "norm / conv / gate / quantize",
};

struct profiler {
    bool    enabled = false;
    int64_t us[PROF_COUNT] = {};
    int64_t total_us = 0, calls = 0;
};

struct prof_scope {
    profiler * pr;
    int        kind;
    int64_t    t0;
    prof_scope(profiler * p, int k, int ith) : pr(p && p->enabled && ith == 0 ? p : nullptr), kind(k), t0(0) {
        if (pr) t0 = ggml_time_us();
    }
    ~prof_scope() { if (pr) pr->us[kind] += ggml_time_us() - t0; }
};

// Everything a custom op needs besides its input tensors. One per graph node,
// rebuilt with the graph on every forward pass.
struct op_params {
    profiler *     prof = nullptr;
    const layout * lay  = nullptr;     // rows of the op's input
    // Work cursor shared by the op's threads: each takes the next few rows, so
    // fast and slow cores both stay busy (a static split waits for the slowest).
    std::atomic<int32_t> next{0};
    // row ops: write u8 + scales for an int8 linear instead of f32
    bool    quant = false;
    int32_t n_blk = 0;
    // RMSNorm
    const float * gain = nullptr;
    float   eps = 0.0f;
    // depthwise conv
    const float * taps = nullptr;      // k * C, tap-major
    int32_t k = 0;
    // DyT + RoPE
    const float * alpha = nullptr, * beta = nullptr;
    const rope_table * rope = nullptr;
    int32_t head_dim = 0;
    bool    head_major = false;        // write (head, row, dim) instead of (row, head, dim)
    // attention
    int32_t n_head = 0, n_kv_head = 0, half = -1;
    std::vector<float> scale;          // per document
    // exclusive gate
    int32_t gate = 0;
    bool    gate_sigmoid = true;
    // MUDD
    const float * w1 = nullptr, * w2 = nullptr, * bias = nullptr;
    int32_t n_mid = 0, n_out = 0, n_src = 0, offset = 0;
    float   mix_scale = 1.0f;
    bool    add_base = false;
    // BGM2S
    const float * a_bias = nullptr;
    // int8 linear
    const i8_weight * i8 = nullptr;
    int32_t n_rows = 0;
    bool    residual = false;
};

} // namespace

struct nextera_context {
    hparams hp;
    std::string tokenizer_json, ftype, sysinfo;

    ggml_backend_t        backend    = nullptr;
    ggml_threadpool *     threadpool = nullptr;
    int32_t               n_threads  = 1;

    ggml_context *        ctx_plain  = nullptr;   // weights read in place
    ggml_context *        ctx_repack = nullptr;   // weights ggml re-lays out for its GEMM kernels
    ggml_backend_buffer_t buf_plain  = nullptr;
    ggml_backend_buffer_t buf_repack = nullptr;
    int32_t               n_repacked = 0;
    std::unordered_map<std::string, ggml_tensor *> tensors;
    std::unordered_map<std::string, std::vector<float>> taps;   // conv kernels, tap-major
    std::unordered_map<std::string, i8_weight> i8;              // weights on the int8 GEMM path

    ggml_gallocr_t        galloc = nullptr;
    std::vector<uint8_t>  graph_mem;

    // per-forward state the custom ops point into
    layout                lay;
    rope_table            rope[2];                // 0: attn / hra, 1: swa
    std::deque<op_params> ops;

    bool has(const std::string & name) const { return tensors.count(name) > 0 || i8.count(name) > 0; }

    int32_t               debug_n_layers = -1;    // run only the first n blocks (and skip out_norm)
    profiler              prof;
    double                last_ms = 0.0;

    ggml_tensor * get(const std::string & name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            fprintf(stderr, "nexterabertv2: missing tensor '%s'\n", name.c_str());
            abort();
        }
        return it->second;
    }
};

namespace {

// ---------------------------------------------------------------------------
// activation quantization (input side of the int8 linear layers)
// ---------------------------------------------------------------------------

#if defined(NEXTERA_INT8)

// Bytes of a quantized activation: T rows of n_in u8, then the scales laid out
// [token / 4][block][token % 4] so four tokens' scales load as one vector.
inline size_t qact_scale_offset(int T, int n_in) { return (size_t) T * n_in; }
inline size_t qact_bytes(int T, int n_in, int n_blk) {
    return qact_scale_offset(T, n_in) + (size_t) ((T + 3) / 4) * n_blk * 4 * sizeof(float);
}

// One row: each block of I8_BLOCK values is scaled by its own max |x|.
inline void quantize_row(const float * xr, uint8_t * qr, float * sx, int t, int n_in, int n_blk) {
    const __m256  sign = _mm256_set1_ps(-0.0f);
    const __m256i voff = _mm256_set1_epi32(NEXTERA_ACT_OFF);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int B = 0; B < n_blk; ++B) {
        const int i0 = B * I8_BLOCK, i1 = std::min(n_in, i0 + I8_BLOCK);
        __m256 vmax = _mm256_setzero_ps();
        for (int i = i0; i < i1; i += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign, _mm256_loadu_ps(xr + i)));
        }
        __m128 m = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_movehdup_ps(m));
        const float amax = _mm_cvtss_f32(m);
        sx[((size_t) (t / 4) * n_blk + B) * 4 + (t % 4)] = amax / (float) NEXTERA_ACT_MAX;
        const __m256 inv = _mm256_set1_ps(amax > 0.0f ? (float) NEXTERA_ACT_MAX / amax : 0.0f);
        for (int i = i0; i < i1; i += 32) {
#define NEXTERA_Q8(o) _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xr + i + (o)), inv)), voff)
            const __m256i ab = _mm256_packs_epi32(NEXTERA_Q8(0), NEXTERA_Q8(8));
            const __m256i cd = _mm256_packs_epi32(NEXTERA_Q8(16), NEXTERA_Q8(24));
#undef NEXTERA_Q8
            _mm256_storeu_si256((__m256i *) (qr + i),
                _mm256_permutevar8x32_epi32(_mm256_packus_epi16(ab, cd), perm));
        }
    }
}

#endif // NEXTERA_INT8

// ---------------------------------------------------------------------------
// row ops. Activations are (channels, rows): row t starts at data + t * C.
//
// for_rows() runs `fn(t, out)` for every output row, handing it either the
// row's place in the f32 result or a scratch row that is then quantized.
// ---------------------------------------------------------------------------

template <typename F>
inline void for_rows(ggml_tensor * dst, op_params & p, int C, int T, int nth, F && fn) {
    const int grain = std::max(1, std::min(16, T / (4 * std::max(1, nth))));
    float * dd = (float *) dst->data;
#if defined(NEXTERA_INT8)
    static thread_local std::vector<float> scratch;
    uint8_t * qb = (uint8_t *) dst->data;
    float * sx = (float *) (qb + qact_scale_offset(T, C));
    if (p.quant && (int) scratch.size() < C) scratch.resize(C);
#endif
    for (;;) {
        const int t0 = p.next.fetch_add(grain, std::memory_order_relaxed);
        if (t0 >= T) break;
        const int t1 = std::min(T, t0 + grain);
        for (int t = t0; t < t1; ++t) {
#if defined(NEXTERA_INT8)
            if (p.quant) {
                fn(t, scratch.data());
                quantize_row(scratch.data(), qb + (size_t) t * C, sx, t, C, p.n_blk);
                continue;
            }
#endif
            fn(t, dd + (size_t) t * C);
        }
    }
}

inline const float * rowf(const ggml_tensor * x, int t) {
    return (const float *) x->data + (size_t) t * x->ne[0];
}

// The rows [lo, hi) of row t's document.
inline void doc_range(const layout * lay, int t, int & lo, int & hi) {
    const int d = lay->doc[t];
    lo = lay->start[d];
    hi = lo + lay->len[d];
}

// x as is (f32 -> quantized)
void op_copy(ggml_tensor * dst, int ith, int nth, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_ROWS, ith);
    const ggml_tensor * x = dst->src[0];
    const int C = (int) x->ne[0];
    for_rows(dst, p, C, (int) x->ne[1], nth, [&](int t, float * out) {
        std::memcpy(out, rowf(x, t), sizeof(float) * C);
    });
}

// RMSNorm with a per-channel gain: x * rsqrt(mean(x^2) + eps) * g
void op_rms_norm(ggml_tensor * dst, int ith, int nth, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_ROWS, ith);
    const ggml_tensor * x = dst->src[0];
    const int C = (int) x->ne[0];
    for_rows(dst, p, C, (int) x->ne[1], nth, [&](int t, float * out) {
        const float * xr = rowf(x, t);
        const float inv = 1.0f / std::sqrt(dot_f32(xr, xr, C) / (float) C + p.eps);
        int i = 0;
#if defined(NEXTERA_AVX2)
        const __m256 vi = _mm256_set1_ps(inv);
        for (; i + 8 <= C; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + i), vi),
                                                    _mm256_loadu_ps(p.gain + i)));
        }
#endif
        for (; i < C; ++i) out[i] = xr[i] * inv * p.gain[i];
    });
}

// relu(x)^2
void op_relu_sqr(ggml_tensor * dst, int ith, int nth, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_ROWS, ith);
    const ggml_tensor * x = dst->src[0];
    const int C = (int) x->ne[0];
    for_rows(dst, p, C, (int) x->ne[1], nth, [&](int t, float * out) {
        const float * xr = rowf(x, t);
        int i = 0;
#if defined(NEXTERA_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        for (; i + 8 <= C; i += 8) {
            const __m256 r = _mm256_max_ps(_mm256_loadu_ps(xr + i), zero);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(r, r));
        }
#endif
        for (; i < C; ++i) {
            const float r = xr[i] > 0.0f ? xr[i] : 0.0f;
            out[i] = r * r;
        }
    });
}

// Exclusive output gate of the attention mixers, per head h (D channels):
//
//   y_h <- act(g1_h) * (y_h - tanh(g2_h) * <y_h, v_h> v_h)
//
// with v_h the unit-normalised value of the row's own token (kv head h / rep).
// The other gates of the "attn" ablations are special cases: "head" keeps g1
// alone, "xsa" the projection alone, "sigmoid" is one sigmoid per channel.
// y: (D * n_head, rows), v: (D * n_kv_head, rows) row-major, g: (2H | H | C, rows) or absent.
void op_out_gate(ggml_tensor * dst, int ith, int nth, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_ROWS, ith);
    const ggml_tensor * y = dst->src[0], * v = dst->src[1], * g = dst->src[2];
    const int C = (int) y->ne[0], D = p.head_dim, H = C / D, rep = H / p.n_kv_head;
    for_rows(dst, p, C, (int) y->ne[1], nth, [&](int t, float * out) {
        const float * yr = rowf(y, t), * vr = rowf(v, t);
        const float * gr = g ? rowf(g, t) : nullptr;
        if (p.gate == GATE_SIGMOID) {
            int i = 0;
#if defined(NEXTERA_AVX2)
            for (; i + 8 <= C; i += 8) {
                _mm256_storeu_ps(out + i, _mm256_mul_ps(sigmoid256(_mm256_loadu_ps(gr + i)), _mm256_loadu_ps(yr + i)));
            }
#endif
            for (; i < C; ++i) out[i] = yr[i] / (1.0f + std::exp(-gr[i]));
            return;
        }
        for (int h = 0; h < H; ++h) {
            const float * yh = yr + (size_t) h * D, * vh = vr + (size_t) (h / rep) * D;
            float * oh = out + (size_t) h * D;
            float g1 = 1.0f, proj = 0.0f;       // out = g1 * (y - proj * v)
            if (p.gate == GATE_EXCLUSIVE || p.gate == GATE_XSA) {
                const float inv = 1.0f / std::max(std::sqrt(dot_f32(vh, vh, D)), 1e-12f);
                const float t2  = p.gate == GATE_XSA ? 1.0f : std::tanh(gr[H + h]);
                proj = t2 * dot_f32(yh, vh, D) * inv * inv;
            }
            if (p.gate != GATE_XSA) {
                g1 = gr[h];
                if (p.gate_sigmoid) g1 = 1.0f / (1.0f + std::exp(-g1));
            }
            int i = 0;
#if defined(NEXTERA_AVX2)
            const __m256 vg = _mm256_set1_ps(g1), vp = _mm256_set1_ps(proj);
            for (; i + 8 <= D; i += 8) {
                _mm256_storeu_ps(oh + i, _mm256_mul_ps(vg,
                    _mm256_fnmadd_ps(vp, _mm256_loadu_ps(vh + i), _mm256_loadu_ps(yh + i))));
            }
#endif
            for (; i < D; ++i) oh[i] = g1 * (yh[i] - proj * vh[i]);
        }
    });
}

// Depthwise 1-D convolution over the rows of each document (zero padding at
// document edges), plus an optional second input:
//   out[t, c] = sum_j w[c, j] * x[t + j - k/2, c]  (+ r[t, c])
void op_dwconv(ggml_tensor * dst, int ith, int nth, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_ROWS, ith);
    const ggml_tensor * x = dst->src[0], * r = dst->src[1];
    const int C = (int) x->ne[0];
    for_rows(dst, p, C, (int) x->ne[1], nth, [&](int t, float * out) {
        int lo, hi;
        doc_range(p.lay, t, lo, hi);
        if (r) std::memcpy(out, rowf(r, t), sizeof(float) * C);
        else   std::memset(out, 0, sizeof(float) * C);
        for (int j = 0; j < p.k; ++j) {
            const int tt = t + j - p.k / 2;
            if (tt < lo || tt >= hi) continue;
            addmul_f32(out, p.taps + (size_t) j * C, rowf(x, tt), C);
        }
    });
}

// MultiheadLily, the input of the state convolution: A * x, where the state
// operator A is the rank-1 outer product of the latent convolution s (r
// channels) and the per-head gains h (n_head), laid out [i * n_head + j].
// s: (r, rows), h: (n_head, rows), x: (C, rows) -> (C, rows)
void op_lily_ax(ggml_tensor * dst, int ith, int nth, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_ROWS, ith);
    const ggml_tensor * s = dst->src[0], * h = dst->src[1], * x = dst->src[2];
    const int R = (int) s->ne[0], NH = (int) h->ne[0], C = (int) x->ne[0];
    for_rows(dst, p, C, (int) x->ne[1], nth, [&](int t, float * out) {
        const float * sr = rowf(s, t), * hr = rowf(h, t), * xr = rowf(x, t);
        for (int i = 0; i < R; ++i) {
            const float si = sr[i];
            const float * xi = xr + (size_t) i * NH;
            float * oi = out + (size_t) i * NH;
            for (int j = 0; j < NH; ++j) oi[j] = si * hr[j] * xi[j];
        }
    });
}

// MultiheadLily state update: the depthwise convolution of A * x, gated by b:
//   out[t] = b[t] * sum_j w[j] * ax[t + j - k/2]
void op_dwconv_mul(ggml_tensor * dst, int ith, int nth, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_ROWS, ith);
    const ggml_tensor * x = dst->src[0], * b = dst->src[1];
    const int C = (int) x->ne[0];
    for_rows(dst, p, C, (int) x->ne[1], nth, [&](int t, float * out) {
        int lo, hi;
        doc_range(p.lay, t, lo, hi);
        const int j0 = std::max(0, lo - (t - p.k / 2)), j1 = std::min(p.k, hi - (t - p.k / 2));
        const float * br = rowf(b, t);
        int i = 0;
#if defined(NEXTERA_AVX2)
        for (; i + 8 <= C; i += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int j = j0; j < j1; ++j) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(p.taps + (size_t) j * C + i),
                                      _mm256_loadu_ps(rowf(x, t + j - p.k / 2) + i), acc);
            }
            _mm256_storeu_ps(out + i, _mm256_mul_ps(acc, _mm256_loadu_ps(br + i)));
        }
#endif
        for (; i < C; ++i) {
            float acc = 0.0f;
            for (int j = j0; j < j1; ++j) acc += p.taps[(size_t) j * C + i] * rowf(x, t + j - p.k / 2)[i];
            out[i] = acc * br[i];
        }
    });
}

// Attention reads one head's keys / values for a run of consecutive positions.
// Stored row-major they are a whole row apart; "head-major" (head, row, dim)
// makes that run contiguous. Element (t, h) of a head-major (D * H, T) tensor:
inline float * head_major_at(float * base, int t, int h, int T, int D) {
    return base + ((size_t) h * T + t) * D;
}

// Separable DyT (beta * tanh(alpha * x), per head channel; skipped without
// alpha) followed by RoPE,
// on a (head_dim * n_head, rows) projection.
void op_qk_prep(ggml_tensor * dst, int ith, int nth, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_ROWS, ith);
    const ggml_tensor * x = dst->src[0];
    const int CH = (int) x->ne[0], T = (int) x->ne[1];
    const int D = p.head_dim, half = D / 2, H = CH / D;
    for_rows(dst, p, CH, T, nth, [&](int t, float * out) {
        const int pos = t - p.lay->start[p.lay->doc[t]];
        const float * c = p.rope->cos.data() + (size_t) pos * half;
        const float * s = p.rope->sin.data() + (size_t) pos * half;
        const float * xr = rowf(x, t);
        for (int h = 0; h < H; ++h) {
            const float * x1 = xr + (size_t) h * D, * x2 = x1 + half;
            float * y1 = p.head_major ? head_major_at((float *) dst->data, t, h, T, D) : out + (size_t) h * D;
            float * y2 = y1 + half;
            int i = 0;
#if defined(NEXTERA_AVX2)
            for (; i + 8 <= half; i += 8) {
                __m256 a = _mm256_loadu_ps(x1 + i), b = _mm256_loadu_ps(x2 + i);
                if (p.alpha) {
                    a = _mm256_mul_ps(_mm256_loadu_ps(p.beta + i),
                                      tanh256(_mm256_mul_ps(_mm256_loadu_ps(p.alpha + i), a)));
                    b = _mm256_mul_ps(_mm256_loadu_ps(p.beta + half + i),
                                      tanh256(_mm256_mul_ps(_mm256_loadu_ps(p.alpha + half + i), b)));
                }
                const __m256 vc = _mm256_loadu_ps(c + i), vs = _mm256_loadu_ps(s + i);
                _mm256_storeu_ps(y1 + i, _mm256_fmadd_ps(a, vc, _mm256_mul_ps(b, vs)));
                _mm256_storeu_ps(y2 + i, _mm256_fnmadd_ps(a, vs, _mm256_mul_ps(b, vc)));
            }
#endif
            for (; i < half; ++i) {
                float a = x1[i], b = x2[i];
                if (p.alpha) {
                    a = p.beta[i] * std::tanh(p.alpha[i] * a);
                    b = p.beta[half + i] * std::tanh(p.alpha[half + i] * b);
                }
                y1[i] = a * c[i] + b * s[i];
                y2[i] = b * c[i] - a * s[i];
            }
        }
    });
}

// (D * H, rows) row-major -> head-major
void op_head_major(ggml_tensor * dst, int ith, int nth, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_ROWS, ith);
    const ggml_tensor * x = dst->src[0];
    const int CH = (int) x->ne[0], T = (int) x->ne[1], D = p.head_dim, H = CH / D;
    for_rows(dst, p, CH, T, nth, [&](int t, float *) {
        const float * xr = rowf(x, t);
        for (int h = 0; h < H; ++h) {
            std::memcpy(head_major_at((float *) dst->data, t, h, T, D), xr + (size_t) h * D, sizeof(float) * D);
        }
    });
}

// Pooler: mean over each document's tokens. (C, rows) -> (C, documents)
void op_doc_mean(ggml_tensor * dst, int ith, int nth, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_ROWS, ith);
    const ggml_tensor * x = dst->src[0];
    const int C = (int) x->ne[0];
    for_rows(dst, p, C, (int) p.lay->len.size(), nth, [&](int d, float * out) {
        const int ts = p.lay->start[d], n = p.lay->len[d];
        std::memset(out, 0, sizeof(float) * C);
        for (int i = 0; i < n; ++i) axpy_f32(out, 1.0f, rowf(x, ts + i), C);
        const float inv = 1.0f / (float) n;
        for (int c = 0; c < C; ++c) out[c] *= inv;
    });
}

// ---------------------------------------------------------------------------
// MUDD skip connections
// ---------------------------------------------------------------------------

// Dynamic weights of one site: (silu(rms_norm(x) W1^T) W2^T + b) * scale.
// (C, rows) -> (ways * sources, rows)
void op_mudd_dw(ggml_tensor * dst, int ith, int nth, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_ROWS, ith);
    const ggml_tensor * x = dst->src[0];
    const int C = (int) x->ne[0], M = p.n_mid, O = p.n_out;
    static thread_local std::vector<float> mid;
    if ((int) mid.size() < M) mid.resize(M);
    for_rows(dst, p, O, (int) x->ne[1], nth, [&](int t, float * out) {
        const float * xr = rowf(x, t);
        const float inv = 1.0f / std::sqrt(dot_f32(xr, xr, C) / (float) C + p.eps);
        for (int m = 0; m < M; ++m) {
            const float a = inv * dot_f32(xr, p.w1 + (size_t) m * C, C);
            mid[m] = a / (1.0f + std::exp(-a));
        }
        for (int o = 0; o < O; ++o) out[o] = (p.bias[o] + dot_f32(mid.data(), p.w2 + (size_t) o * M, M)) * p.mix_scale;
    });
}

// One way of a site: (base +) scale * sum_l dw[offset + l] * h_l.
// src: dw, h_0 .. h_{n-1} [, base]
void op_mudd_mix(ggml_tensor * dst, int ith, int nth, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_ROWS, ith);
    const ggml_tensor * dw = dst->src[0];
    const ggml_tensor * base = p.add_base ? dst->src[1 + p.n_src] : nullptr;
    const int C = (int) dst->src[1]->ne[0];
    for_rows(dst, p, C, (int) dw->ne[1], nth, [&](int t, float * out) {
        const float * wr = rowf(dw, t) + p.offset;
        if (base) std::memcpy(out, rowf(base, t), sizeof(float) * C);
        else      std::memset(out, 0, sizeof(float) * C);
        for (int l = 0; l < p.n_src; ++l) axpy_f32(out, p.mix_scale * wr[l], rowf(dst->src[1 + l], t), C);
    });
}

// ---------------------------------------------------------------------------
// BGM2S: bidirectional grouped-query Mamba-2S
//
//   y_i = sum_j (Q_i . K_j) M_ij dt_j V_j,   M_ij = prod_{min(i,j) < k <= max(i,j)} a_k
//
// evaluated as the plain two-way recurrence: a (D, D) state per kv head per
// direction, which at D = 64 is 16 KiB and stays in L1. Each row of a state only
// ever touches itself, so a few rows of one (document, kv head) are the unit of
// work, and the result does not depend on how the work is split.
// ---------------------------------------------------------------------------

inline float softplus_f32(float x) {
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

// Everything between in_proj and the scan. u: (conv_dim + 2G, rows) holds
// [V K Q | dt_raw | a_raw] of every token; this writes [conv(V K Q) | dt | a]:
//   conv   depthwise, reads [t - 1, t] of the same document
//   dt     softplus(dt_raw)
//   a      exp(-softplus(a_raw + a_bias))
void op_bgm_prep(ggml_tensor * dst, int ith, int nth, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_ROWS, ith);
    const ggml_tensor * u = dst->src[0];
    const int CU = (int) u->ne[0], G = p.n_kv_head, CC = CU - 2 * G;
    const float * w0 = p.taps, * w1 = p.taps + CC;      // taps of t - 1 and of t
    for_rows(dst, p, CU, (int) u->ne[1], nth, [&](int t, float * out) {
        const float * cur = rowf(u, t);
        const float * prev = t > p.lay->start[p.lay->doc[t]] ? rowf(u, t - 1) : nullptr;
        int i = 0;
#if defined(NEXTERA_AVX2)
        for (; i + 8 <= CC; i += 8) {
            __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(w1 + i), _mm256_loadu_ps(cur + i));
            if (prev) acc = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i), _mm256_loadu_ps(prev + i), acc);
            _mm256_storeu_ps(out + i, acc);
        }
#endif
        for (; i < CC; ++i) out[i] = w1[i] * cur[i] + (prev ? w0[i] * prev[i] : 0.0f);
        for (int g = 0; g < G; ++g) {
            out[CC + g] = softplus_f32(cur[CC + g]);
            out[CC + G + g] = std::exp(-softplus_f32(cur[CC + G + g] + (p.a_bias ? p.a_bias[g] : 0.0f)));
        }
    });
}

// s <- decay * s + c * in;  returns <s, rd>
inline float bgm_step(float * s, float decay, float c, const float * in, const float * rd, int n) {
    int i = 0;
    float out = 0.0f;
#if defined(NEXTERA_AVX2)
    const __m256 vd = _mm256_set1_ps(decay), vc = _mm256_set1_ps(c);
    __m256 a0 = _mm256_setzero_ps(), a1 = a0;
    for (; i + 16 <= n; i += 16) {
        const __m256 x0 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(s + i),     _mm256_mul_ps(vc, _mm256_loadu_ps(in + i)));
        const __m256 x1 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(s + i + 8), _mm256_mul_ps(vc, _mm256_loadu_ps(in + i + 8)));
        _mm256_storeu_ps(s + i, x0);
        _mm256_storeu_ps(s + i + 8, x1);
        a0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(rd + i), a0);
        a1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(rd + i + 8), a1);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 x0 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(s + i), _mm256_mul_ps(vc, _mm256_loadu_ps(in + i)));
        _mm256_storeu_ps(s + i, x0);
        a0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(rd + i), a0);
    }
    out = hsum256(_mm256_add_ps(a0, a1));
#endif
    for (; i < n; ++i) {
        s[i] = decay * s[i] + c * in[i];
        out += s[i] * rd[i];
    }
    return out;
}

const int BGM_ROWS = 8;     // state rows per work item

// prep: (conv_dim + 2G, rows) as op_bgm_prep writes it -> y: (D * n_head, rows).
// Query head h reads the state of kv head h / (n_head / n_kv_head).
void op_bgm_scan(ggml_tensor * dst, int ith, int, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_SCAN, ith);
    const ggml_tensor * u = dst->src[0];
    const int D = p.head_dim, H = p.n_head, G = p.n_kv_head, R = H / G;
    const size_t CU = (size_t) u->ne[0], CY = (size_t) D * H, CC = (size_t) (2 * G + H) * D;
    const float * ub = (const float *) u->data;
    float * yb = (float *) dst->data;
    const int blocks = (D + BGM_ROWS - 1) / BGM_ROWS;
    const int n_tasks = (int) p.lay->len.size() * G * blocks;
    static thread_local std::vector<float> state;
    if (state.size() < (size_t) BGM_ROWS * D) state.resize((size_t) BGM_ROWS * D);
    float * s = state.data();
    for (;;) {
        const int task = p.next.fetch_add(1, std::memory_order_relaxed);
        if (task >= n_tasks) break;
        const int doc = task / (G * blocks), g = (task / blocks) % G;
        const int p0 = (task % blocks) * BGM_ROWS, p1 = std::min(D, p0 + BGM_ROWS);
        const int lo = p.lay->start[doc], hi = lo + p.lay->len[doc];
        const size_t ov = (size_t) g * D, ok = (size_t) (G + g) * D, oq = (size_t) (2 * G + g * R) * D;
        const size_t oy = (size_t) g * R * D;
        // Up: state = sum over j <= t, so the diagonal is counted here and only here.
        std::fill(s, s + (size_t) BGM_ROWS * D, 0.0f);
        for (int t = lo; t < hi; ++t) {
            const float * tok = ub + (size_t) t * CU;
            const float * v = tok + ov, * k = tok + ok, * q = tok + oq;
            float * out = yb + (size_t) t * CY + oy;
            const float dt = tok[CC + g], a = tok[CC + G + g];
            for (int r = p0; r < p1; ++r) {
                float * row = s + (size_t) (r - p0) * D;
                out[r] = bgm_step(row, a, dt * v[r], k, q, D);
                for (int j = 1; j < R; ++j) out[(size_t) j * D + r] = dot_f32(row, q + (size_t) j * D, D);
            }
        }
        // Down: state at t = a_{t+1} (state at t+1 + dt_{t+1} V_{t+1} K_{t+1}^T).
        std::fill(s, s + (size_t) BGM_ROWS * D, 0.0f);
        for (int t = hi - 2; t >= lo; --t) {
            const float * tok = ub + (size_t) t * CU, * tok1 = tok + CU;
            const float * v1 = tok1 + ov, * k1 = tok1 + ok, * q = tok + oq;
            float * out = yb + (size_t) t * CY + oy;
            const float dt1 = tok1[CC + g], a1 = tok1[CC + G + g];
            for (int r = p0; r < p1; ++r) {
                float * row = s + (size_t) (r - p0) * D;
                out[r] += bgm_step(row, a1, a1 * dt1 * v1[r], k1, q, D);
                for (int j = 1; j < R; ++j) out[(size_t) j * D + r] += dot_f32(row, q + (size_t) j * D, D);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// attention
// ---------------------------------------------------------------------------

#if defined(NEXTERA_AVX2)

// head_dim 64, one (query, head). Keys / values of consecutive positions are
// `stride` floats apart.
//
// Scores of keys [j0, j1): the query sits in 8 registers and 8 keys are scored
// at a time. j0 must be a multiple of 8, so that splitting a key range into
// blocks does not change which keys share a group (results stay bit-identical).
inline void scores_d64(const float * q, const float * k, size_t stride, int j0, int j1, float scale, float * sc) {
    const __m256 q0 = _mm256_loadu_ps(q),      q1 = _mm256_loadu_ps(q + 8);
    const __m256 q2 = _mm256_loadu_ps(q + 16), q3 = _mm256_loadu_ps(q + 24);
    const __m256 q4 = _mm256_loadu_ps(q + 32), q5 = _mm256_loadu_ps(q + 40);
    const __m256 q6 = _mm256_loadu_ps(q + 48), q7 = _mm256_loadu_ps(q + 56);
    const __m256 vscale = _mm256_set1_ps(scale);
#define NEXTERA_DOT64(kp) \
    _mm256_fmadd_ps(q7, _mm256_loadu_ps((kp) + 56), _mm256_fmadd_ps(q6, _mm256_loadu_ps((kp) + 48), \
    _mm256_fmadd_ps(q5, _mm256_loadu_ps((kp) + 40), _mm256_fmadd_ps(q4, _mm256_loadu_ps((kp) + 32), \
    _mm256_fmadd_ps(q3, _mm256_loadu_ps((kp) + 24), _mm256_fmadd_ps(q2, _mm256_loadu_ps((kp) + 16), \
    _mm256_fmadd_ps(q1, _mm256_loadu_ps((kp) + 8),  _mm256_mul_ps(q0, _mm256_loadu_ps(kp)))))))))
    int j = j0;
    for (; j + 8 <= j1; j += 8) {
        const float * kp = k + (size_t) j * stride;
        const __m256 a0 = NEXTERA_DOT64(kp),              a1 = NEXTERA_DOT64(kp + stride);
        const __m256 a2 = NEXTERA_DOT64(kp + 2 * stride), a3 = NEXTERA_DOT64(kp + 3 * stride);
        const __m256 a4 = NEXTERA_DOT64(kp + 4 * stride), a5 = NEXTERA_DOT64(kp + 5 * stride);
        const __m256 a6 = NEXTERA_DOT64(kp + 6 * stride), a7 = NEXTERA_DOT64(kp + 7 * stride);
        // eight 8-lane sums -> one vector of eight totals
        const __m256 h0 = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
        const __m256 h1 = _mm256_hadd_ps(_mm256_hadd_ps(a4, a5), _mm256_hadd_ps(a6, a7));
        const __m256 t = _mm256_add_ps(_mm256_permute2f128_ps(h0, h1, 0x20), _mm256_permute2f128_ps(h0, h1, 0x31));
        _mm256_storeu_ps(sc + j, _mm256_mul_ps(t, vscale));
    }
    for (; j < j1; ++j) sc[j] = scale * hsum256(NEXTERA_DOT64(k + (size_t) j * stride));
#undef NEXTERA_DOT64
}

// acc (8 registers' worth, 64 floats) += sum over keys [j0, j1) of w[j] * inv * v[j]
inline void values_d64(const float * w, float inv, const float * v, size_t stride, int j0, int j1, float * acc) {
    __m256 o0 = _mm256_loadu_ps(acc),      o1 = _mm256_loadu_ps(acc + 8);
    __m256 o2 = _mm256_loadu_ps(acc + 16), o3 = _mm256_loadu_ps(acc + 24);
    __m256 o4 = _mm256_loadu_ps(acc + 32), o5 = _mm256_loadu_ps(acc + 40);
    __m256 o6 = _mm256_loadu_ps(acc + 48), o7 = _mm256_loadu_ps(acc + 56);
    for (int j = j0; j < j1; ++j) {
        const float * vp = v + (size_t) j * stride;
        const __m256 c = _mm256_set1_ps(w[j] * inv);
        o0 = _mm256_fmadd_ps(c, _mm256_loadu_ps(vp),      o0);
        o1 = _mm256_fmadd_ps(c, _mm256_loadu_ps(vp + 8),  o1);
        o2 = _mm256_fmadd_ps(c, _mm256_loadu_ps(vp + 16), o2);
        o3 = _mm256_fmadd_ps(c, _mm256_loadu_ps(vp + 24), o3);
        o4 = _mm256_fmadd_ps(c, _mm256_loadu_ps(vp + 32), o4);
        o5 = _mm256_fmadd_ps(c, _mm256_loadu_ps(vp + 40), o5);
        o6 = _mm256_fmadd_ps(c, _mm256_loadu_ps(vp + 48), o6);
        o7 = _mm256_fmadd_ps(c, _mm256_loadu_ps(vp + 56), o7);
    }
    _mm256_storeu_ps(acc,      o0); _mm256_storeu_ps(acc + 8,  o1);
    _mm256_storeu_ps(acc + 16, o2); _mm256_storeu_ps(acc + 24, o3);
    _mm256_storeu_ps(acc + 32, o4); _mm256_storeu_ps(acc + 40, o5);
    _mm256_storeu_ps(acc + 48, o6); _mm256_storeu_ps(acc + 56, o7);
}

#endif // NEXTERA_AVX2

// One (query, head): scores against n keys, softmax, weighted sum of the values.
inline void attend(const float * q, const float * k, const float * v, size_t stride, int n, int D,
                   float scale, float * sc, float * out) {
#if defined(NEXTERA_AVX2)
    if (D == 64) {
        scores_d64(q, k, stride, 0, n, scale, sc);
        const float inv = 1.0f / softmax_exp(sc, n);
        std::memset(out, 0, sizeof(float) * 64);
        values_d64(sc, inv, v, stride, 0, n, out);
        return;
    }
#endif
    for (int j = 0; j < n; ++j) sc[j] = scale * dot_f32(q, k + (size_t) j * stride, D);
    const float inv = 1.0f / softmax_exp(sc, n);
    std::memset(out, 0, sizeof(float) * D);
    for (int j = 0; j < n; ++j) axpy_f32(out, sc[j] * inv, v + (size_t) j * stride, D);
}

// Past this many keys, one head's keys no longer fit in cache and attending one
// query at a time would stream them from memory once per query. Queries that
// share a key range are then processed together, a block of keys at a time.
const int ATTN_BLOCK_KEYS = 1024;       // multiple of 8 (see scores_d64)
const int ATTN_BLOCK_MIN  = 2048;

// Grouped-query attention inside each document, optionally restricted to the
// band |i - j| <= half. q: (D * n_head, rows) row-major; k / v: (D * n_kv_head,
// rows) head-major.
void op_attention(ggml_tensor * dst, int ith, int nth, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_ATTN, ith);
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2];
    const int D = p.head_dim, H = p.n_head, G = p.n_kv_head, rep = H / G;
    const int CQ = D * H, T = (int) q->ne[1];
    const float * kd = (const float *) k->data;
    const float * vd = (const float *) v->data;
    float * dd = (float *) dst->data;
    static thread_local std::vector<float> scores, inv;
    const int max_grain = p.half < 0 && T >= ATTN_BLOCK_MIN ? 32 : 8;
    const int grain = std::max(1, std::min(max_grain, T / (4 * std::max(1, nth))));
    for (;;) {
        const int t0 = p.next.fetch_add(grain, std::memory_order_relaxed);
        if (t0 >= T) break;
        const int t1 = std::min(T, t0 + grain);
        // head outermost: neighbouring queries read the same stretch of one
        // head's keys and values, which then stays in cache
        for (int h = 0; h < H; ++h) {
            const size_t go = (size_t) (h / rep) * T * D;
            for (int t = t0; t < t1;) {
                int lo, hi;
                doc_range(p.lay, t, lo, hi);
                const float scale = p.scale[p.lay->doc[t]];
#if defined(NEXTERA_AVX2)
                if (D == 64 && p.half < 0 && hi - lo >= ATTN_BLOCK_MIN) {
                    // every query of this document in the chunk sees keys [lo, hi)
                    const int te = std::min(t1, hi), nq = te - t, n = hi - lo;
                    const size_t row = (size_t) n + 8;
                    if (scores.size() < row * nq) scores.resize(row * nq);
                    if ((int) inv.size() < nq) inv.resize(nq);
                    const float * kh = kd + go + (size_t) lo * D, * vh = vd + go + (size_t) lo * D;
                    for (int j0 = 0; j0 < n; j0 += ATTN_BLOCK_KEYS) {
                        const int j1 = std::min(n, j0 + ATTN_BLOCK_KEYS);
                        for (int i = 0; i < nq; ++i) {
                            scores_d64(rowf(q, t + i) + (size_t) h * D, kh, (size_t) D, j0, j1, scale,
                                       scores.data() + row * i);
                        }
                    }
                    for (int i = 0; i < nq; ++i) {
                        inv[i] = 1.0f / softmax_exp(scores.data() + row * i, n);
                        std::memset(dd + (size_t) (t + i) * CQ + (size_t) h * D, 0, sizeof(float) * 64);
                    }
                    for (int j0 = 0; j0 < n; j0 += ATTN_BLOCK_KEYS) {
                        const int j1 = std::min(n, j0 + ATTN_BLOCK_KEYS);
                        for (int i = 0; i < nq; ++i) {
                            values_d64(scores.data() + row * i, inv[i], vh, (size_t) D, j0, j1,
                                       dd + (size_t) (t + i) * CQ + (size_t) h * D);
                        }
                    }
                    t = te;
                    continue;
                }
#endif
                if (p.half >= 0) {
                    lo = std::max(lo, t - p.half);
                    hi = std::min(hi, t + p.half + 1);
                }
                const int n = hi - lo;
                if ((int) scores.size() < n + 8) scores.resize((size_t) n + 8);
                attend(rowf(q, t) + (size_t) h * D, kd + go + (size_t) lo * D, vd + go + (size_t) lo * D,
                       (size_t) D, n, D, scale, scores.data(),
                       dd + (size_t) t * CQ + (size_t) h * D);
                ++t;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// int8 linear layers
//
// ggml evaluates a quantized mul_mat by unpacking the 4-bit weights inside the
// inner loop. Here the weights of a quantized file are instead expanded once,
// at load time, to s8 with a float scale per (row, 256 inputs), the activations
// are quantized to u8 with a scale per (token, 256 inputs), and the product is
//
//   y[t, r] = sum_B  sw[B, r] * sx[t, B] * ( sum_i w8[r, i] * x8[t, i]  -  OFF * sum_i w8[r, i] )
//
// whose inner sum is pure integer work: 12 vpdpbusd (3 rows x 4 tokens) per 32
// inputs. The 8-bit grid is 8-16x finer than a 4-bit block's, so re-gridding a
// Q4 weight costs ~1% of the error it already has (see README, "Accuracy").
// ---------------------------------------------------------------------------

#if defined(NEXTERA_INT8)

// Sums the eight lanes of four accumulators: lane k of the result = sum(a_k).
inline __m128i reduce4_epi32(__m256i a0, __m256i a1, __m256i a2, __m256i a3) {
    const __m256i s = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
    return _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}

#define NEXTERA_W(p, i) _mm256_loadu_si256((const __m256i *) ((p) + (i)))

// 3 weight rows (r, r+1, r+2) x 4 tokens (t .. t+3). `out` / `res` point at
// token t's output row / residual row (res may be NULL).
inline void i8_kernel_3x4(const i8_weight & w, const uint8_t * xq, const float * sxq,
                          int r, float * out, const float * res) {
    const int n_in = w.n_in, n_out = w.n_out;
    const int8_t * w0 = w.w.data() + (size_t) r * n_in, * w1 = w0 + n_in, * w2 = w1 + n_in;
    const uint8_t * x0 = xq, * x1 = x0 + n_in, * x2 = x1 + n_in, * x3 = x2 + n_in;
    __m128 f0 = _mm_setzero_ps(), f1 = f0, f2 = f0;
    for (int B = 0; B < w.n_blk; ++B) {
        const int i0 = B * I8_BLOCK, i1 = std::min(n_in, i0 + I8_BLOCK);
        __m256i a00 = _mm256_setzero_si256(), a01 = a00, a02 = a00, a03 = a00;
        __m256i a10 = a00, a11 = a00, a12 = a00, a13 = a00;
        __m256i a20 = a00, a21 = a00, a22 = a00, a23 = a00;
        for (int i = i0; i < i1; i += 32) {
            const __m256i v0 = NEXTERA_W(x0, i), v1 = NEXTERA_W(x1, i);
            const __m256i v2 = NEXTERA_W(x2, i), v3 = NEXTERA_W(x3, i);
            a00 = NEXTERA_DPBUSD(a00, v0, NEXTERA_W(w0, i));
            a01 = NEXTERA_DPBUSD(a01, v1, NEXTERA_W(w0, i));
            a02 = NEXTERA_DPBUSD(a02, v2, NEXTERA_W(w0, i));
            a03 = NEXTERA_DPBUSD(a03, v3, NEXTERA_W(w0, i));
            a10 = NEXTERA_DPBUSD(a10, v0, NEXTERA_W(w1, i));
            a11 = NEXTERA_DPBUSD(a11, v1, NEXTERA_W(w1, i));
            a12 = NEXTERA_DPBUSD(a12, v2, NEXTERA_W(w1, i));
            a13 = NEXTERA_DPBUSD(a13, v3, NEXTERA_W(w1, i));
            a20 = NEXTERA_DPBUSD(a20, v0, NEXTERA_W(w2, i));
            a21 = NEXTERA_DPBUSD(a21, v1, NEXTERA_W(w2, i));
            a22 = NEXTERA_DPBUSD(a22, v2, NEXTERA_W(w2, i));
            a23 = NEXTERA_DPBUSD(a23, v3, NEXTERA_W(w2, i));
        }
        const __m128    sx = _mm_loadu_ps(sxq + (size_t) B * 4);
        const float *   sw = w.scale.data() + (size_t) B * w.n_pad + r;
        const int32_t * of = w.off.data() + (size_t) B * w.n_pad + r;
        __m128i s;
        s  = _mm_add_epi32(reduce4_epi32(a00, a01, a02, a03), _mm_set1_epi32(of[0]));
        f0 = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(s), sx), _mm_set1_ps(sw[0]), f0);
        s  = _mm_add_epi32(reduce4_epi32(a10, a11, a12, a13), _mm_set1_epi32(of[1]));
        f1 = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(s), sx), _mm_set1_ps(sw[1]), f1);
        s  = _mm_add_epi32(reduce4_epi32(a20, a21, a22, a23), _mm_set1_epi32(of[2]));
        f2 = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(s), sx), _mm_set1_ps(sw[2]), f2);
    }
    // rows (f0, f1, f2) x tokens (lanes) -> three values per token
    float y[3][4];
    _mm_storeu_ps(y[0], f0);
    _mm_storeu_ps(y[1], f1);
    _mm_storeu_ps(y[2], f2);
    for (int k = 0; k < 4; ++k) {
        float * o = out + (size_t) k * n_out + r;
        if (res) {
            const float * rr = res + (size_t) k * n_out + r;
            o[0] = rr[0] + y[0][k];
            o[1] = rr[1] + y[1][k];
            o[2] = rr[2] + y[2][k];
        } else {
            o[0] = y[0][k];
            o[1] = y[1][k];
            o[2] = y[2][k];
        }
    }
}

// 4 weight rows (r .. r+3) x 1 token: the edges the 3x4 kernel leaves over.
inline void i8_kernel_4x1(const i8_weight & w, const uint8_t * x, const float * sxq, int k,
                          int r, float * out, const float * res) {
    const int n_in = w.n_in, n_out = w.n_out, n_pad = w.n_pad;
    const int8_t * w0 = w.w.data() + (size_t) r * n_in, * w1 = w0 + n_in, * w2 = w1 + n_in, * w3 = w2 + n_in;
    __m128 f = _mm_setzero_ps();
    for (int B = 0; B < w.n_blk; ++B) {
        const int i0 = B * I8_BLOCK, i1 = std::min(n_in, i0 + I8_BLOCK);
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        for (int i = i0; i < i1; i += 32) {
            const __m256i v = NEXTERA_W(x, i);
            a0 = NEXTERA_DPBUSD(a0, v, NEXTERA_W(w0, i));
            a1 = NEXTERA_DPBUSD(a1, v, NEXTERA_W(w1, i));
            a2 = NEXTERA_DPBUSD(a2, v, NEXTERA_W(w2, i));
            a3 = NEXTERA_DPBUSD(a3, v, NEXTERA_W(w3, i));
        }
        const __m128i s = _mm_add_epi32(reduce4_epi32(a0, a1, a2, a3),
            _mm_loadu_si128((const __m128i *) (w.off.data() + (size_t) B * n_pad + r)));
        // same operation order as the 3x4 kernel, so a token's result does not
        // depend on which kernel its position in the batch selects
        f = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(s), _mm_set1_ps(sxq[(size_t) B * 4 + k])),
                         _mm_loadu_ps(w.scale.data() + (size_t) B * n_pad + r), f);
    }
    if (r + 4 > n_out) {
        // the last rows of a layer whose width is not a multiple of 4
        float y[4];
        _mm_storeu_ps(y, f);
        for (int i = 0; r + i < n_out; ++i) out[r + i] = res ? res[r + i] + y[i] : y[i];
        return;
    }
    if (res) f = _mm_add_ps(_mm_loadu_ps(res + r), f);
    _mm_storeu_ps(out + r, f);
}

#undef NEXTERA_W

// (quantized activations [, residual]) -> f32 (n_out, T)
void op_linear_i8(ggml_tensor * dst, int ith, int, void * ud) {
    op_params & p = *(op_params *) ud;
    prof_scope ps(p.prof, PROF_LINEAR, ith);
    const i8_weight & w = *p.i8;
    const int n_in = w.n_in, n_out = w.n_out, n_blk = w.n_blk, T = p.n_rows;
    const uint8_t * qb = (const uint8_t *) dst->src[0]->data;
    const float * sx = (const float *) (qb + qact_scale_offset(T, n_in));
    const float * res = p.residual ? (const float *) dst->src[1]->data : nullptr;
    float * out = (float *) dst->data;

    // Work items = (token block, row chunk). A token block's activations stay in
    // L1 while the weight rows stream past. Items are kept small (a few
    // microseconds): the op ends when its slowest thread finishes its last item.
    const int tok_blk = std::max(4, std::min(64, (32 * 1024 / n_in) & ~3));
    const int row_chk = 12;                                 // multiple of 12
    const int n_tb = (T + tok_blk - 1) / tok_blk, n_rc = (n_out + row_chk - 1) / row_chk;
    const int main_rows = n_out - n_out % 12;               // rows the 3-row kernel covers
    for (;;) {
        const int item = p.next.fetch_add(1, std::memory_order_relaxed);
        if (item >= n_tb * n_rc) break;
        const int t0 = (item / n_rc) * tok_blk, t1 = std::min(T, t0 + tok_blk);
        const int r0 = (item % n_rc) * row_chk, r1 = std::min(n_out, r0 + row_chk);
        const int rm = std::min(r1, main_rows), tq = t0 + ((t1 - t0) & ~3);
        for (int r = r0; r < rm; r += 3) {
            for (int t = t0; t < tq; t += 4) {
                i8_kernel_3x4(w, qb + (size_t) t * n_in, sx + (size_t) (t / 4) * n_blk * 4, r,
                              out + (size_t) t * n_out, res ? res + (size_t) t * n_out : nullptr);
            }
        }
        for (int t = t0; t < t1; ++t) {
            // leftover tokens take every row; leftover rows take every token
            const int rs = t < tq ? rm : r0;
            for (int r = rs; r < r1; r += 4) {
                i8_kernel_4x1(w, qb + (size_t) t * n_in, sx + (size_t) (t / 4) * n_blk * 4, t % 4, r,
                              out + (size_t) t * n_out, res ? res + (size_t) t * n_out : nullptr);
            }
        }
    }
}

// Expands one weight matrix (any ggml type) to the int8 layout.
void build_i8_weight(i8_weight & w, ggml_type type, const void * data, int n_in, int n_out, int n_threads) {
    w.n_in  = n_in;
    w.n_out = n_out;
    w.n_pad = (n_out + 3) / 4 * 4;
    w.n_blk = (n_in + I8_BLOCK - 1) / I8_BLOCK;
    w.w.assign((size_t) n_in * w.n_pad, 0);
    w.scale.assign((size_t) w.n_blk * w.n_pad, 0.0f);
    w.off.assign((size_t) w.n_blk * w.n_pad, 0);
    const size_t row_bytes = ggml_row_size(type, n_in);
    const ggml_type_traits * tt = ggml_get_type_traits(type);
    std::atomic<int> next(0);
    auto work = [&]() {
        std::vector<float> row(n_in);
        for (;;) {
            const int r = next.fetch_add(1);
            if (r >= n_out) break;
            const void * src = (const uint8_t *) data + (size_t) r * row_bytes;
            if (type == GGML_TYPE_F32)      std::memcpy(row.data(), src, sizeof(float) * n_in);
            else if (type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, row.data(), n_in);
            else                            tt->to_float(src, row.data(), n_in);
            int8_t * q = w.w.data() + (size_t) r * n_in;
            for (int B = 0; B < w.n_blk; ++B) {
                const int i0 = B * I8_BLOCK, i1 = std::min(n_in, i0 + I8_BLOCK);
                float amax = 0.0f;
                for (int i = i0; i < i1; ++i) amax = std::max(amax, std::fabs(row[i]));
                const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                int32_t sum = 0;
                for (int i = i0; i < i1; ++i) {
                    q[i] = (int8_t) std::lround(row[i] * inv);
                    sum += q[i];
                }
                w.scale[(size_t) B * w.n_pad + r] = amax / 127.0f;
                w.off[(size_t) B * w.n_pad + r]   = -NEXTERA_ACT_OFF * sum;
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < n_threads; ++i) pool.emplace_back(work);
    work();
    for (std::thread & th : pool) th.join();
}

#endif // NEXTERA_INT8

// ---------------------------------------------------------------------------
// graph construction
// ---------------------------------------------------------------------------

// An activation as a linear layer can consume it: f32, quantized, or both.
struct act {
    ggml_tensor * f = nullptr;   // (C, T) f32
    ggml_tensor * q = nullptr;   // quantized (see qact_bytes)
    int64_t C = 0, T = 0;
};

struct builder {
    nextera_context & c;
    ggml_context *    g;
    // quantized copies of f32 activations, shared by the int8 linears reading them
    mutable std::unordered_map<ggml_tensor *, ggml_tensor *> qcache;

    ggml_tensor * w(const std::string & name) const { return c.get(name); }

    op_params * params() const {
        c.ops.emplace_back();
        c.ops.back().prof = &c.prof;
        return &c.ops.back();
    }

    // True if every one of these weights runs on the int8 GEMM, i.e. their
    // shared input is only ever needed quantized.
    bool int8_only(std::initializer_list<std::string> names) const {
        for (const std::string & n : names) {
            if (!c.i8.count(n)) return false;
        }
        return true;
    }

    // A row op node producing (C, T), as f32 or quantized.
    act row_op(ggml_custom_op_t fun, const std::vector<ggml_tensor *> & args, int64_t C, int64_t T,
               op_params * p, bool quant) const {
        std::vector<ggml_tensor *> a;
        for (ggml_tensor * t : args) {
            if (t) a.push_back(t);
        }
        act r;
        r.C = C;
        r.T = T;
#if defined(NEXTERA_INT8)
        if (quant) {
            p->quant = true;
            p->n_blk = (int32_t) ((C + I8_BLOCK - 1) / I8_BLOCK);
            const int64_t n = (int64_t) ((qact_bytes((int) T, (int) C, p->n_blk) + 3) / 4);
            r.q = ggml_custom_4d(g, GGML_TYPE_F32, n, 1, 1, 1, a.data(), (int) a.size(), fun, GGML_N_TASKS_MAX, p);
            return r;
        }
#else
        (void) quant;
#endif
        r.f = ggml_custom_4d(g, GGML_TYPE_F32, C, T, 1, 1, a.data(), (int) a.size(), fun, GGML_N_TASKS_MAX, p);
        return r;
    }

    act of(ggml_tensor * f) const {
        act r;
        r.f = f;
        r.C = f->ne[0];
        r.T = f->ne[1];
        return r;
    }

    // y = W x (+ residual)
    ggml_tensor * linear(const std::string & name, const act & x, ggml_tensor * residual = nullptr) const {
#if defined(NEXTERA_INT8)
        auto it = c.i8.find(name);
        if (it != c.i8.end()) {
            ggml_tensor * q = x.q;
            if (!q) {
                ggml_tensor *& cached = qcache[x.f];
                if (!cached) cached = row_op(op_copy, {x.f}, x.C, x.T, params(), true).q;
                q = cached;
            }
            op_params * p = params();
            p->i8       = &it->second;
            p->n_rows   = (int32_t) x.T;
            p->residual = residual != nullptr;
            ggml_tensor * a[2] = { q, residual };
            return ggml_custom_4d(g, GGML_TYPE_F32, it->second.n_out, x.T, 1, 1, a, residual ? 2 : 1,
                                  op_linear_i8, GGML_N_TASKS_MAX, p);
        }
#endif
        GGML_ASSERT(x.f != nullptr);
        ggml_tensor * y = ggml_mul_mat(g, w(name), x.f);
        return residual ? ggml_add(g, residual, y) : y;
    }

    act rms_norm(const std::string & name, ggml_tensor * x, bool quant) const {
        op_params * p = params();
        p->gain = (const float *) w(name)->data;
        p->eps  = c.hp.rms_eps;
        return row_op(op_rms_norm, {x}, x->ne[0], x->ne[1], p, quant);
    }

    op_params * conv_params(const std::string & name, int64_t C) const {
        op_params * p = params();
        const std::vector<float> & taps = c.taps.at(name);
        p->lay  = &c.lay;
        p->taps = taps.data();
        p->k    = (int32_t) (taps.size() / (size_t) C);
        return p;
    }

    ggml_tensor * qk_prep(const std::string & norm, ggml_tensor * x, const layout * lay,
                          const rope_table * rope, bool head_major, bool dyt) const {
        op_params * p = params();
        p->head_major = head_major;
        p->lay      = lay;
        p->alpha    = dyt ? (const float *) w(norm + ".alpha")->data : nullptr;
        p->beta     = dyt ? (const float *) w(norm + ".beta")->data : nullptr;
        p->rope     = rope;
        p->head_dim = c.hp.head_dim;
        return row_op(op_qk_prep, {x}, x->ne[0], x->ne[1], p, false).f;
    }

    // Length-dependent query scale (Scalable-Softmax) for `n` attended keys.
    float ssmax_scale(const std::string & pre, int n) const {
        if (c.hp.ssmax == SSMAX_NONE) return 1.0f;
        const float s  = *(const float *) w(pre + "scalable_factor.s")->data;
        const float ln = std::log((float) std::max(n, 1));
        if (c.hp.ssmax == SSMAX_SSMAX) return s * ln;
        const float b = *(const float *) w(pre + "scalable_factor.b")->data;
        return s * ln + c.hp.ssmax_base + std::max(b, 0.0f);
    }

    // The value way of a MUDD site, handed to the "attn" block above it.
    struct mudd_value {
        ggml_tensor * dw = nullptr;
        std::vector<ggml_tensor *> hs;
        int32_t offset = 0;
    };

    // Grouped-query attention of the q / k / v projections within each document.
    // `hv` is the input of the value projection: `h` itself unless a MUDD value
    // way was added to it. Returns y; *v_row receives the row-major values.
    ggml_tensor * attention(const std::string & pre, const act & h, const act & hv, const rope_table * rope,
                            int half, bool ssmax, bool dyt, ggml_tensor ** v_row) const {
        const layout * lay = &c.lay;
        ggml_tensor * q = qk_prep(pre + "q_norm", linear(pre + "c_q.weight", h), lay, rope, false, dyt);
        ggml_tensor * k = qk_prep(pre + "k_norm", linear(pre + "c_k.weight", h), lay, rope, true, dyt);
        ggml_tensor * v = linear(pre + "c_v.weight", hv);
        *v_row = v;
        op_params * pv = params();
        pv->head_dim = c.hp.head_dim;
        v = row_op(op_head_major, {v}, v->ne[0], v->ne[1], pv, false).f;
        op_params * p = params();
        p->lay       = lay;
        p->head_dim  = c.hp.head_dim;
        p->n_head    = c.hp.n_head;
        p->n_kv_head = c.hp.n_kv_head;
        p->half      = half;
        p->scale.resize(lay->len.size());
        const float base = 1.0f / std::sqrt((float) c.hp.head_dim);
        for (size_t d = 0; d < lay->len.size(); ++d) {
            p->scale[d] = base * (ssmax ? ssmax_scale(pre, lay->len[d]) : 1.0f);
        }
        ggml_tensor * a[3] = { q, k, v };
        return ggml_custom_4d(g, GGML_TYPE_F32, q->ne[0], q->ne[1], 1, 1, a, 3, op_attention,
                              GGML_N_TASKS_MAX, p);
    }

    // full ("attn") and sliding-window ("swa") attention with the exclusive output gate:
    //   x + c_proj(gate(attention(norm(x))))
    ggml_tensor * mix_attn(const std::string & pre, ggml_tensor * x, bool swa, const mudd_value * mv) const {
        const bool qkv_i8 = int8_only({pre + "c_q.weight", pre + "c_k.weight", pre + "c_v.weight"});
        const act h = rms_norm(norm_name(pre), x, qkv_i8 && !mv);
        act hv = h;
        if (mv) {
            // values read norm(x) + 1.15 * sum_l dw_l h_l
            op_params * p = params();
            p->n_src     = (int32_t) mv->hs.size();
            p->offset    = mv->offset;
            p->mix_scale = MUDD_VALUE_SCALE;
            p->add_base  = true;
            std::vector<ggml_tensor *> a = { mv->dw };
            a.insert(a.end(), mv->hs.begin(), mv->hs.end());
            a.push_back(h.f);
            hv = row_op(op_mudd_mix, a, h.C, h.T, p, int8_only({pre + "c_v.weight"}));
        }
        const int half = swa ? std::max(1, c.hp.swa_window / 2) : -1;
        const gate_type gate = swa ? GATE_EXCLUSIVE : c.hp.attn_gate;
        ggml_tensor * v_row = nullptr;
        ggml_tensor * y = attention(pre, h, hv, &c.rope[swa ? 1 : 0], half, !swa, swa || c.hp.qk_dyt, &v_row);
        if (gate == GATE_NONE) return linear(pre + "c_proj.weight", of(y), x);
        ggml_tensor * gl = gate == GATE_XSA ? nullptr : linear(pre + "c_gate.weight", of(y));
        op_params * p = params();
        p->gate         = gate;
        p->gate_sigmoid = c.hp.gate_sigmoid;
        p->head_dim     = c.hp.head_dim;
        p->n_kv_head    = c.hp.n_kv_head;
        const act gz = row_op(op_out_gate, {y, v_row, gl}, y->ne[0], y->ne[1], p,
                              int8_only({pre + "c_proj.weight"}));
        return linear(pre + "c_proj.weight", gz, x);
    }

    // MultiheadLily: liquid convolution with a low-rank, multi-head state operator
    //   A = conv(in_proj h) (x) h_proj h;   x + c_proj(B_proj h * conv(A * x_proj h))
    ggml_tensor * mix_lily(const std::string & pre, ggml_tensor * x) const {
        const int64_t C = x->ne[0], T = x->ne[1];
        const act h = rms_norm(norm_name(pre), x,
                               int8_only({pre + "ltc_conv.in_proj.weight", pre + "ltc_conv.h_proj.weight",
                                          pre + "x_proj.weight", pre + "B_proj.weight"}));
        ggml_tensor * z  = linear(pre + "ltc_conv.in_proj.weight", h);
        ggml_tensor * s  = row_op(op_dwconv, {z}, z->ne[0], T, conv_params(pre + "ltc_conv.kernel", z->ne[0]), false).f;
        ggml_tensor * hg = linear(pre + "ltc_conv.h_proj.weight", h);
        ggml_tensor * xp = linear(pre + "x_proj.weight", h);
        ggml_tensor * ax = row_op(op_lily_ax, {s, hg, xp}, C, T, params(), false).f;
        ggml_tensor * b  = linear(pre + "B_proj.weight", h);
        const act st = row_op(op_dwconv_mul, {ax, b}, C, T, conv_params(pre + "state_conv.depthwise.weight", C),
                              int8_only({pre + "c_proj.weight"}));
        return linear(pre + "c_proj.weight", st, x);
    }

    // BGM2S: x + c_proj(out_norm(scan(conv(in_proj(norm(x))))))
    ggml_tensor * mix_bgm(const std::string & pre, ggml_tensor * x) const {
        const int64_t C = x->ne[0], T = x->ne[1];
        const int G = c.hp.n_kv_head;
        const act h = rms_norm(norm_name(pre), x, int8_only({pre + "in_proj.weight"}));
        ggml_tensor * u = linear(pre + "in_proj.weight", h);
        op_params * pp = conv_params(pre + "conv.weight", u->ne[0] - 2 * G);
        pp->n_kv_head = G;
        pp->a_bias    = c.tensors.count(pre + "a_bias") ? (const float *) w(pre + "a_bias")->data : nullptr;
        ggml_tensor * prep = row_op(op_bgm_prep, {u}, u->ne[0], T, pp, false).f;
        op_params * p = params();
        p->lay       = &c.lay;
        p->head_dim  = c.hp.head_dim;
        p->n_head    = c.hp.n_head;
        p->n_kv_head = G;
        ggml_tensor * y = ggml_custom_4d(g, GGML_TYPE_F32, C, T, 1, 1, &prep, 1, op_bgm_scan, GGML_N_TASKS_MAX, p);
        const act n = rms_norm(pre + "out_norm.weight", y, int8_only({pre + "c_proj.weight"}));
        return linear(pre + "c_proj.weight", n, x);
    }

    // The MUDD site after block `l`, if any: x + sum_l dw_l h_l; with two ways,
    // `mv` receives what the next block's value projection needs.
    ggml_tensor * mudd(int l, ggml_tensor * x, std::unordered_map<int, ggml_tensor *> & hiddens,
                       mudd_value & mv, bool & have_mv) const {
        have_mv = false;
        if (c.hp.mudd.empty()) return x;
        const hparams::mudd_site * site = nullptr;
        for (const hparams::mudd_site & s : c.hp.mudd) {
            if (s.layer == l) site = &s;
            // a hidden state is kept while some site still reads it
            if (std::find(s.sources.begin(), s.sources.end(), l) != s.sources.end()) hiddens[l] = x;
        }
        if (!site) return x;
        const std::string pre = "mudd." + std::to_string(l) + ".";
        const int L = (int) site->sources.size();
        op_params * pd = params();
        pd->w1        = (const float *) w(pre + "w1")->data;
        pd->w2        = (const float *) w(pre + "w2")->data;
        pd->bias      = (const float *) w(pre + "bias")->data;
        pd->n_mid     = (int32_t) w(pre + "w1")->ne[1];
        pd->n_out     = site->n_way * L;
        pd->mix_scale = 0.2f / std::sqrt((float) L);
        pd->eps       = 1.1920929e-07f;         // F.rms_norm's default: the fp32 epsilon
        ggml_tensor * dw = row_op(op_mudd_dw, {x}, pd->n_out, x->ne[1], pd, false).f;
        std::vector<ggml_tensor *> hs;
        for (int32_t src : site->sources) hs.push_back(hiddens.at(src));
        op_params * pm = params();
        pm->n_src    = L;
        pm->add_base = true;
        std::vector<ggml_tensor *> a = { dw };
        a.insert(a.end(), hs.begin(), hs.end());
        a.push_back(x);
        if (site->n_way == 2) {
            mv.dw     = dw;
            mv.hs     = hs;
            mv.offset = L;
            have_mv   = true;
        }
        return row_op(op_mudd_mix, a, x->ne[0], x->ne[1], pm, false).f;
    }

    // "blocks.3.attn." -> "blocks.3.attn_norm.weight"
    static std::string norm_name(const std::string & pre) {
        return pre.substr(0, pre.size() - 1) + "_norm.weight";
    }

    ggml_tensor * encoder(ggml_tensor * tokens, ggml_tensor * types = nullptr) const {
        ggml_tensor * x = ggml_get_rows(g, w("embedding.weight"), tokens);
        if (types) x = ggml_add(g, x, ggml_get_rows(g, w("token_type_embeddings.weight"), types));
        const int n_layer = c.debug_n_layers >= 0 ? std::min(c.debug_n_layers, c.hp.n_layer) : c.hp.n_layer;
        std::unordered_map<int, ggml_tensor *> hiddens;
        hiddens[-1] = x;
        mudd_value mv;
        bool have_mv = false;
        for (int l = 0; l < n_layer; ++l) {
            const std::string blk = "blocks." + std::to_string(l) + ".";
            const std::string pre = blk + "attn.";
            switch (c.hp.block_types[l]) {
                case MIX_LILY: x = mix_lily(pre, x);        break;
                case MIX_SWA:  x = mix_attn(pre, x, true, nullptr);  break;
                case MIX_ATTN: x = mix_attn(pre, x, false, have_mv ? &mv : nullptr); break;
                case MIX_BGM:  x = mix_bgm(pre, x);         break;
            }
            // x + c_proj(relu(c_fc(norm(x)))^2)
            const act h = rms_norm(blk + "mlp_norm.weight", x, int8_only({blk + "mlp.c_fc.weight"}));
            ggml_tensor * u = linear(blk + "mlp.c_fc.weight", h);
            const act r = row_op(op_relu_sqr, {u}, u->ne[0], u->ne[1], params(),
                                 int8_only({blk + "mlp.c_proj.weight"}));
            x = linear(blk + "mlp.c_proj.weight", r, x);
            x = mudd(l, x, hiddens, mv, have_mv);
        }
        if (c.debug_n_layers >= 0) return x;
        x = ggml_norm(g, x, c.hp.ln_eps);
        return ggml_add(g, ggml_mul(g, x, w("out_norm.weight")), w("out_norm.bias"));
    }

    // dense (no bias) -> GELU -> LayerNorm (gain only): the transform of the MLM
    // head ("mlm."), of the per-token heads ("head.") and of the pooler ("pooler.")
    ggml_tensor * transform(const std::string & pre, const act & x) const {
        ggml_tensor * h = ggml_gelu_erf(g, linear(pre + "dense.weight", x));
        return ggml_mul(g, ggml_norm(g, h, c.hp.ln_eps), w(pre + "norm.weight"));
    }

    // pooler_output: the transform of each document's mean hidden state. (C, rows) -> (C, documents)
    ggml_tensor * pooler(ggml_tensor * x) const {
        op_params * p = params();
        p->lay = &c.lay;
        const act m = row_op(op_doc_mean, {x}, x->ne[0], (int64_t) c.lay.len.size(), p,
                             int8_only({"pooler.dense.weight"}));
        return transform("pooler.", m);
    }

    // classifier logits: per document for the pooled tasks, per token for the others
    ggml_tensor * classifier(ggml_tensor * x) const {
        const bool pooled = c.hp.cls == CLS_SEQUENCE || c.hp.cls == CLS_CHOICE;
        ggml_tensor * h = pooled ? pooler(x) : transform("head.", of(x));
        return ggml_add(g, linear("classifier.weight", of(h)), w("classifier.bias"));
    }
};

// cos / sin of position * 1 / base^(2i / head_dim), computed in fp32 the way the
// PyTorch model builds its table.
void build_rope(rope_table & r, int n_pos, float base, int head_dim) {
    if (r.n_pos >= n_pos && r.base == base) return;
    const int half = head_dim / 2;
    r.n_pos = n_pos;
    r.base  = base;
    r.cos.resize((size_t) n_pos * half);
    r.sin.resize((size_t) n_pos * half);
    std::vector<float> inv(half);
    for (int i = 0; i < half; ++i) inv[i] = 1.0f / std::pow(base, (float) (2 * i) / (float) head_dim);
    for (int t = 0; t < n_pos; ++t) {
        for (int i = 0; i < half; ++i) {
            const float a = (float) t * inv[i];
            r.cos[(size_t) t * half + i] = std::cos(a);
            r.sin[(size_t) t * half + i] = std::sin(a);
        }
    }
}

// Lays the batch out and (re)builds whatever the custom ops read from the context.
bool prepare_batch(nextera_context & c, const int32_t * lengths, int32_t n_seqs) {
    if (n_seqs <= 0) return false;
    int max_len = 0;
    for (int i = 0; i < n_seqs; ++i) {
        if (lengths[i] <= 0) {
            fprintf(stderr, "nexterabertv2: empty sequence in batch\n");
            return false;
        }
        max_len = std::max(max_len, lengths[i]);
    }
    c.lay.build(lengths, n_seqs);

    float base = c.hp.rope_base;
    if (c.hp.ntk_train_len > 0 && max_len > c.hp.ntk_train_len) {
        // Dynamic NTK scaling stretches the base by the sequence length, so one
        // table cannot serve sequences of different lengths.
        if (n_seqs > 1) {
            fprintf(stderr, "nexterabertv2: sequences beyond rope.ntk_train_length must be encoded one at a time\n");
            return false;
        }
        const double d = c.hp.head_dim;
        base = (float) ((double) base * std::pow((double) max_len / c.hp.ntk_train_len, d / (d - 2.0)));
    }
    build_rope(c.rope[0], max_len, base, c.hp.head_dim);
    build_rope(c.rope[1], max_len, c.hp.swa_rope_base, c.hp.head_dim);
    return true;
}

const size_t GRAPH_NODES = 4096;

ggml_context * new_graph_ctx(nextera_context & c) {
    const size_t need = ggml_tensor_overhead() * GRAPH_NODES + ggml_graph_overhead_custom(GRAPH_NODES, false);
    if (c.graph_mem.size() < need) c.graph_mem.resize(need);
    ggml_init_params ip = { c.graph_mem.size(), c.graph_mem.data(), true };
    c.ops.clear();
    return ggml_init(ip);
}

bool compute(nextera_context & c, ggml_cgraph * gf) {
    if (!ggml_gallocr_alloc_graph(c.galloc, gf)) {
        fprintf(stderr, "nexterabertv2: failed to allocate the compute buffer\n");
        return false;
    }
    return true;
}

const char * ftype_name(uint32_t ft) {
    switch (ft) {
        case 0:  return "F32";
        case 1:  return "F16";
        case 2:  return "Q4_0";
        case 3:  return "Q4_1";
        case 7:  return "Q8_0";
        case 8:  return "Q5_0";
        case 9:  return "Q5_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K_S";
        case 12: return "Q3_K_M";
        case 13: return "Q3_K_L";
        case 14: return "Q4_K_S";
        case 15: return "Q4_K_M";
        case 16: return "Q5_K_S";
        case 17: return "Q5_K_M";
        case 18: return "Q6_K";
        default: return "unknown";
    }
}

uint32_t kv_u32(const gguf_context * gg, const char * key, uint32_t def, bool required = false) {
    const int64_t id = gguf_find_key(gg, key);
    if (id < 0) {
        if (required) { fprintf(stderr, "nexterabertv2: missing key '%s'\n", key); abort(); }
        return def;
    }
    return gguf_get_val_u32(gg, id);
}

float kv_f32(const gguf_context * gg, const char * key, float def) {
    const int64_t id = gguf_find_key(gg, key);
    return id < 0 ? def : gguf_get_val_f32(gg, id);
}

std::string kv_str(const gguf_context * gg, const char * key, const char * def) {
    const int64_t id = gguf_find_key(gg, key);
    return id < 0 ? def : gguf_get_val_str(gg, id);
}

// The buffer type ggml's CPU backend uses to re-lay out quantized weights for
// its interleaved GEMM kernels (NULL if this build has none).
ggml_backend_buffer_type_t find_repack_buft(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto fn = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (!fn) return nullptr;
    ggml_backend_buffer_type_t * bufts = fn(dev);
    return (bufts && *bufts) ? *bufts : nullptr;
}

// Would mul_mat(weight, f32 activations) run on the repacked layout?
bool repack_supported(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft, const ggml_tensor * meta) {
    if (!buft || ggml_n_dims(meta) != 2 || !ggml_is_quantized(meta->type)) return false;
    ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * wt = ggml_new_tensor_2d(ctx, meta->type, meta->ne[0], meta->ne[1]);
    ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, meta->ne[0], 16);
    ggml_tensor * op = ggml_mul_mat(ctx, wt, xt);
    wt->buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    const bool ok = wt->buffer && ggml_backend_dev_supports_op(dev, op);
    if (wt->buffer) ggml_backend_buffer_free(wt->buffer);
    ggml_free(ctx);
    return ok;
}

std::vector<int32_t> parse_int_list(const char * s) {
    std::vector<int32_t> out;
    while (*s) {
        char * end = nullptr;
        const long v = strtol(s, &end, 10);
        if (end == s) break;
        out.push_back((int32_t) v);
        s = (*end == ',') ? end + 1 : end;
    }
    return out;
}

bool ends_with(const std::string & s, const char * suf) {
    const size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

int64_t file_seek(FILE * f, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(f, (__int64) off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}

// ggml reports every repacked tensor at INFO level; keep warnings and errors only.
int g_log_verbosity = 0;

void log_callback(enum ggml_log_level level, const char * text, void *) {
    static bool show = true;
    if (level != GGML_LOG_LEVEL_CONT) {     // a continuation follows the line it continues
        show = level >= GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_NONE || g_log_verbosity >= 2;
    }
    if (show) fputs(text, stderr);
}

// Every tensor the graph of this file's encoder and heads will ask for, so that
// an incomplete file is refused when it is loaded instead of failing mid-forward.
std::vector<std::string> required_tensors(const hparams & hp) {
    std::vector<std::string> r = { "embedding.weight", "out_norm.weight", "out_norm.bias" };
    auto add = [&r](const std::string & pre, std::initializer_list<const char *> names) {
        for (const char * n : names) r.push_back(pre + n);
    };
    for (int l = 0; l < hp.n_layer && l < (int) hp.block_types.size(); ++l) {
        const std::string blk = "blocks." + std::to_string(l) + ".", pre = blk + "attn.";
        add(blk, { "attn_norm.weight", "mlp_norm.weight", "mlp.c_fc.weight", "mlp.c_proj.weight" });
        add(pre, { "c_proj.weight" });
        const mixer_type mt = hp.block_types[l];
        if (mt == MIX_LILY) {
            add(pre, { "ltc_conv.in_proj.weight", "ltc_conv.h_proj.weight", "ltc_conv.kernel",
                       "x_proj.weight", "B_proj.weight", "state_conv.depthwise.weight" });
            continue;
        }
        if (mt == MIX_BGM) {
            add(pre, { "in_proj.weight", "conv.weight", "out_norm.weight" });
            continue;
        }
        add(pre, { "c_q.weight", "c_k.weight", "c_v.weight" });
        const gate_type gate = mt == MIX_SWA ? GATE_EXCLUSIVE : hp.attn_gate;
        if (gate != GATE_XSA && gate != GATE_NONE) add(pre, { "c_gate.weight" });
        if (mt == MIX_SWA || hp.qk_dyt) add(pre, { "q_norm.alpha", "q_norm.beta", "k_norm.alpha", "k_norm.beta" });
        if (mt != MIX_SWA && hp.ssmax != SSMAX_NONE) {
            add(pre, { "scalable_factor.s" });
            if (hp.ssmax == SSMAX_SSSMAX) add(pre, { "scalable_factor.b" });
        }
    }
    for (const hparams::mudd_site & site : hp.mudd) {
        add("mudd." + std::to_string(site.layer) + ".", { "w1", "w2", "bias" });
    }
    if (hp.has_mlm) add("mlm.", { "dense.weight", "norm.weight", "bias" });
    if (hp.cls != CLS_NONE) {
        add("classifier.", { "weight", "bias" });
        const bool pooled = hp.cls == CLS_SEQUENCE || hp.cls == CLS_CHOICE;
        add(pooled ? "pooler." : "head.", { "dense.weight", "norm.weight" });
    }
    return r;
}

void reset_threadpool(nextera_context & c, int n_threads) {
    if (n_threads <= 0) {
        // All cores but ~10%: the pool's threads spin between graph nodes, so a
        // core lost to anything else stalls every one of them.
        const int hw = (int) std::max(1u, std::thread::hardware_concurrency());
        n_threads = hw - hw / 10;
    }
    c.n_threads = n_threads;
    ggml_backend_cpu_set_n_threads(c.backend, n_threads);
    ggml_backend_cpu_set_threadpool(c.backend, nullptr);
    if (c.threadpool) ggml_threadpool_free(c.threadpool);
    ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
    c.threadpool = ggml_threadpool_new(&tpp);
    ggml_backend_cpu_set_threadpool(c.backend, c.threadpool);
}

} // namespace

// ---------------------------------------------------------------------------
// C API
// ---------------------------------------------------------------------------

struct nextera_params nextera_default_params(void) {
    nextera_params p;
    p.n_threads  = 0;
    p.use_repack = 1;
    p.use_int8   = 1;
    p.verbosity  = 0;
    return p;
}

struct nextera_context * nextera_load(const char * path, struct nextera_params params) {
    ggml_time_init();
    const int64_t t_start = ggml_time_us();
    g_log_verbosity = params.verbosity;
    ggml_log_set(log_callback, nullptr);

    ggml_context * meta = nullptr;
    gguf_init_params gp = { true, &meta };
    gguf_context * gg = gguf_init_from_file(path, gp);
    if (!gg) {
        fprintf(stderr, "nexterabertv2: failed to open '%s'\n", path);
        return nullptr;
    }
    if (kv_str(gg, "general.architecture", "") != "nexterabert_v2") {
        fprintf(stderr, "nexterabertv2: '%s' is not a nexterabert_v2 GGUF (general.architecture = '%s')\n",
                path, kv_str(gg, "general.architecture", "").c_str());
        gguf_free(gg);
        ggml_free(meta);
        return nullptr;
    }

    nextera_context * c = new nextera_context();
    hparams & hp = c->hp;
    hp.n_vocab       = kv_u32(gg, "nexterabert_v2.vocab_size", 0, true);
    hp.n_embd        = kv_u32(gg, "nexterabert_v2.embedding_length", 0, true);
    hp.n_layer       = kv_u32(gg, "nexterabert_v2.block_count", 0, true);
    hp.n_inter       = kv_u32(gg, "nexterabert_v2.feed_forward_length", 0, true);
    hp.n_head        = kv_u32(gg, "nexterabert_v2.attention.head_count", 0, true);
    hp.n_kv_head     = kv_u32(gg, "nexterabert_v2.attention.head_count_kv", 0, true);
    hp.head_dim      = hp.n_head > 0 ? hp.n_embd / hp.n_head : 0;
    hp.swa_window    = kv_u32(gg, "nexterabert_v2.swa.window", 256);
    hp.ntk_train_len = kv_u32(gg, "nexterabert_v2.rope.ntk_train_length", 0);
    hp.rope_base     = kv_f32(gg, "nexterabert_v2.rope.freq_base", 100000.0f);
    hp.swa_rope_base = kv_f32(gg, "nexterabert_v2.swa.rope.freq_base", 10000.0f);
    hp.ssmax_base    = kv_f32(gg, "nexterabert_v2.ssmax.base", 0.1f);
    hp.rms_eps       = kv_f32(gg, "nexterabert_v2.rms_norm_epsilon", 1e-8f);
    hp.ln_eps        = kv_f32(gg, "nexterabert_v2.layer_norm_epsilon", 1e-5f);
    hp.cls_id        = (int32_t) kv_u32(gg, "tokenizer.ggml.cls_token_id", (uint32_t) -1);
    hp.sep_id        = (int32_t) kv_u32(gg, "tokenizer.ggml.seperator_token_id", (uint32_t) -1);
    hp.pad_id        = (int32_t) kv_u32(gg, "tokenizer.ggml.padding_token_id", (uint32_t) -1);
    hp.mask_id       = (int32_t) kv_u32(gg, "tokenizer.ggml.mask_token_id", (uint32_t) -1);
    {
        const int64_t id = gguf_find_key(gg, "nexterabert_v2.mlm_head");
        hp.has_mlm = id >= 0 && gguf_get_val_bool(gg, id);
    }
    const std::string task = kv_str(gg, "nexterabert_v2.classifier.task", "");
    for (int i = CLS_SEQUENCE; i <= CLS_QA; ++i) {
        if (task == CLS_NAMES[i]) hp.cls = (cls_task) i;
    }
    {
        const int64_t id = gguf_find_key(gg, "nexterabert_v2.classifier.labels");
        for (size_t i = 0; id >= 0 && i < gguf_get_arr_n(gg, id); ++i) {
            hp.labels.push_back(gguf_get_arr_str(gg, id, i));
        }
    }
    const std::string mode = kv_str(gg, "nexterabert_v2.ssmax.mode", "sssmax");
    hp.ssmax = mode == "none" ? SSMAX_NONE : mode == "ssmax" ? SSMAX_SSMAX : SSMAX_SSSMAX;

    bool ok = true;
    {
        const std::string gate = kv_str(gg, "nexterabert_v2.attention.gate", "exclusive");
        if      (gate == "exclusive") hp.attn_gate = GATE_EXCLUSIVE;
        else if (gate == "head")      hp.attn_gate = GATE_HEAD;
        else if (gate == "xsa")       hp.attn_gate = GATE_XSA;
        else if (gate == "sigmoid")   hp.attn_gate = GATE_SIGMOID;
        else if (gate == "none")      hp.attn_gate = GATE_NONE;
        else { fprintf(stderr, "nexterabertv2: unsupported attention gate '%s'\n", gate.c_str()); ok = false; }
        hp.gate_sigmoid = kv_str(gg, "nexterabert_v2.attention.gate_activation", "sigmoid") != "linear";
        hp.qk_dyt       = kv_str(gg, "nexterabert_v2.attention.qk_norm", "dyt") != "none";
    }
    {
        // MUDD sites: the layers they follow and, per site, its sources as "a,b,c"
        const int64_t il = gguf_find_key(gg, "nexterabert_v2.mudd.layers");
        const int64_t is = gguf_find_key(gg, "nexterabert_v2.mudd.sources");
        const size_t n = il < 0 ? 0 : gguf_get_arr_n(gg, il);
        if (n > 0 && (is < 0 || gguf_get_arr_n(gg, is) != n)) {
            fprintf(stderr, "nexterabertv2: mudd.layers and mudd.sources do not match\n");
            ok = false;
        }
        for (size_t i = 0; ok && i < n; ++i) {
            hparams::mudd_site site;
            const void * data = gguf_get_arr_data(gg, il);
            switch (gguf_get_arr_type(gg, il)) {
                case GGUF_TYPE_INT32:  case GGUF_TYPE_UINT32: site.layer = ((const int32_t *) data)[i]; break;
                case GGUF_TYPE_INT64:  case GGUF_TYPE_UINT64: site.layer = (int32_t) ((const int64_t *) data)[i]; break;
                case GGUF_TYPE_INT16:  case GGUF_TYPE_UINT16: site.layer = ((const int16_t *) data)[i]; break;
                case GGUF_TYPE_INT8:   case GGUF_TYPE_UINT8:  site.layer = ((const int8_t *) data)[i]; break;
                default: fprintf(stderr, "nexterabertv2: mudd.layers is not an integer array\n"); ok = false;
            }
            for (int32_t src : parse_int_list(gguf_get_arr_str(gg, is, i))) {
                if (src < -1 || src > site.layer) {
                    fprintf(stderr, "nexterabertv2: MUDD site %d reads layer %d\n", site.layer, src);
                    ok = false;
                }
                site.sources.push_back(src);
            }
            if (site.sources.empty() || site.sources.size() > 8) ok = false;
            hp.mudd.push_back(site);
        }
    }
    if (!task.empty() && hp.cls == CLS_NONE) {
        fprintf(stderr, "nexterabertv2: unsupported classifier task '%s'\n", task.c_str());
        ok = false;
    }
    {
        const int64_t id = gguf_find_key(gg, "nexterabert_v2.block_types");
        const size_t n = id < 0 ? 0 : gguf_get_arr_n(gg, id);
        if ((int32_t) n != hp.n_layer) {
            fprintf(stderr, "nexterabertv2: block_types has %zu entries, expected %d\n", n, hp.n_layer);
            ok = false;
        }
        for (size_t i = 0; ok && i < n; ++i) {
            const std::string t = gguf_get_arr_str(gg, id, i);
            if      (t == "lily") hp.block_types.push_back(MIX_LILY);
            else if (t == "swa")  hp.block_types.push_back(MIX_SWA);
            else if (t == "attn") hp.block_types.push_back(MIX_ATTN);
            else if (t == "bgm2s" || t == "abgm2s" || t == "bimamba2s") hp.block_types.push_back(MIX_BGM);
            else if (t == "hra") {
                fprintf(stderr, "nexterabertv2: the 'hra' mixer has no kernel in this runtime "
                                "(no released NexteraBERT v2 model uses it)\n");
                ok = false;
            }
            else { fprintf(stderr, "nexterabertv2: unsupported block type '%s'\n", t.c_str()); ok = false; }
        }
    }
    if (hp.n_head <= 0 || hp.n_kv_head <= 0 || hp.n_embd % hp.n_head != 0
        || hp.head_dim % 2 != 0 || hp.n_head % hp.n_kv_head != 0) {
        fprintf(stderr, "nexterabertv2: unsupported head layout\n");
        ok = false;
    }

    c->tokenizer_json = kv_str(gg, "tokenizer.huggingface.json", "");
    c->ftype = ftype_name(kv_u32(gg, "general.file_type", 0));

    FILE * f = ok ? ggml_fopen(path, "rb") : nullptr;
    if (!f) {
        gguf_free(gg);
        ggml_free(meta);
        delete c;
        return nullptr;
    }

    c->backend = ggml_backend_cpu_init();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_buffer_type_t repack_buft = (params.use_repack && dev) ? find_repack_buft(dev) : nullptr;

    const int64_t n_tensors = gguf_get_n_tensors(gg);
    ggml_init_params wp = { ggml_tensor_overhead() * (size_t) (n_tensors + 1), nullptr, true };
    c->ctx_plain  = ggml_init(wp);
    c->ctx_repack = ggml_init(wp);

    // Where each tensor lives: on the int8 GEMM path (quantized linear weights,
    // when this build has the kernel), in ggml's repack buffer, or as is.
    std::vector<bool> repack(n_tensors, false), to_i8(n_tensors, false);
    bool quantized_file = false;
    for (int64_t i = 0; i < n_tensors; ++i) {
        quantized_file = quantized_file
            || ggml_is_quantized(ggml_get_tensor(meta, gguf_get_tensor_name(gg, i))->type);
    }
    for (int64_t i = 0; i < n_tensors; ++i) {
        const std::string name = gguf_get_tensor_name(gg, i);
        ggml_tensor * mt = ggml_get_tensor(meta, name.c_str());
        // The embedding matrices are read row-wise (get_rows) and must keep their plain layout.
        const bool gemm = name != "embedding.weight" && name != "mlm.decoder.weight"
                          && name != "token_type_embeddings.weight"
                          && ggml_n_dims(mt) == 2 && ggml_is_quantized(mt->type);
#if defined(NEXTERA_INT8)
        // MultiheadLily's per-head gains (n_head rows) are too small for the
        // quantizer to touch, but they read the same activation as the three
        // big projections next to them: in a quantized file they join the int8
        // path, so that activation is only ever needed quantized.
        const bool gains = quantized_file && ggml_n_dims(mt) == 2 && mt->type == GGML_TYPE_F32
                           && ends_with(name, ".ltc_conv.h_proj.weight");
        to_i8[i] = params.use_int8 && (gemm || gains) && mt->ne[0] % 32 == 0;
#endif
        if (to_i8[i]) continue;
        repack[i] = gemm && repack_supported(dev, repack_buft, mt);
        ggml_tensor * t = ggml_dup_tensor(repack[i] ? c->ctx_repack : c->ctx_plain, mt);
        ggml_set_name(t, name.c_str());
        c->tensors[name] = t;
        c->n_repacked += repack[i] ? 1 : 0;
    }
    c->buf_plain = ggml_backend_alloc_ctx_tensors_from_buft(c->ctx_plain, ggml_backend_cpu_buffer_type());
    if (c->n_repacked > 0) {
        c->buf_repack = ggml_backend_alloc_ctx_tensors_from_buft(c->ctx_repack, repack_buft);
    }

    std::vector<uint8_t> tmp;
    const uint64_t data_off = gguf_get_data_offset(gg);
    const int load_threads = (int) std::max(1u, std::thread::hardware_concurrency());
    for (int64_t i = 0; ok && i < n_tensors; ++i) {
        const std::string name = gguf_get_tensor_name(gg, i);
        ggml_tensor * t = to_i8[i] ? ggml_get_tensor(meta, name.c_str()) : c->tensors[name];
        const size_t n = ggml_nbytes(t);
        tmp.resize(n);
        if (file_seek(f, data_off + gguf_get_tensor_offset(gg, i)) != 0 || fread(tmp.data(), 1, n, f) != n) {
            fprintf(stderr, "nexterabertv2: failed to read tensor '%s'\n", name.c_str());
            ok = false;
            break;
        }
#if defined(NEXTERA_INT8)
        if (to_i8[i]) {
            build_i8_weight(c->i8[name], t->type, tmp.data(), (int) t->ne[0], (int) t->ne[1], load_threads);
            continue;
        }
#endif
        ggml_backend_tensor_set(t, tmp.data(), 0, n);

        // Conv kernels are stored (k, C) per channel; the op wants one row per tap.
        if (ends_with(name, ".depthwise.weight") || ends_with(name, ".kernel") || ends_with(name, ".conv.weight")) {
            const int k = (int) t->ne[0], C = (int) t->ne[1];
            const float * src = (const float *) tmp.data();
            std::vector<float> & taps = c->taps[name];
            taps.resize((size_t) k * C);
            for (int ch = 0; ch < C; ++ch) {
                for (int j = 0; j < k; ++j) taps[(size_t) j * C + ch] = src[(size_t) ch * k + j];
            }
        }
    }
    fclose(f);
    gguf_free(gg);
    ggml_free(meta);

    hp.has_pooler = c->has("pooler.dense.weight") && c->has("pooler.norm.weight");
    if (ok && c->tensors.count("token_type_embeddings.weight")) {
        hp.n_types = (int32_t) c->tensors["token_type_embeddings.weight"]->ne[1];
    }
    if (ok && hp.cls != CLS_NONE && c->tensors.count("classifier.bias")) {
        hp.n_labels = (int32_t) c->tensors["classifier.bias"]->ne[0];
        if ((int32_t) hp.labels.size() != hp.n_labels) hp.labels.clear();
    }
    for (const std::string & name : ok ? required_tensors(hp) : std::vector<std::string>()) {
        if (c->has(name)) continue;
        fprintf(stderr, "nexterabertv2: '%s' has no tensor '%s': not a complete nexterabert file "
                        "(convert the checkpoint again with python/convert_hf_to_gguf.py)\n", path, name.c_str());
        ok = false;
        break;
    }
    // A site has one way (residual) or two (residual + value): the rows of its W2.
    for (hparams::mudd_site & site : hp.mudd) {
        if (!ok) break;
        const std::string pre = "mudd." + std::to_string(site.layer) + ".";
        const ggml_tensor * w1 = c->tensors.count(pre + "w1") ? c->tensors[pre + "w1"] : nullptr;
        const ggml_tensor * w2 = c->tensors.count(pre + "w2") ? c->tensors[pre + "w2"] : nullptr;
        const ggml_tensor * b  = c->tensors.count(pre + "bias") ? c->tensors[pre + "bias"] : nullptr;
        const int64_t L = (int64_t) site.sources.size();
        const bool plain = w1 && w2 && b && w1->type == GGML_TYPE_F32 && w2->type == GGML_TYPE_F32
                           && b->type == GGML_TYPE_F32;
        if (!plain || w1->ne[0] != hp.n_embd || w2->ne[0] != w1->ne[1] || b->ne[0] != w2->ne[1]
            || (w2->ne[1] != L && w2->ne[1] != 2 * L)) {
            fprintf(stderr, "nexterabertv2: MUDD site %d has unexpected tensors\n", site.layer);
            ok = false;
            break;
        }
        site.n_way = (int32_t) (w2->ne[1] / L);
    }
    if (!ok) {
        nextera_free(c);
        return nullptr;
    }

    c->galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    reset_threadpool(*c, params.n_threads);

    char info[512];
    snprintf(info, sizeof(info),
             "AVX2 = %d | AVX_VNNI = %d | FMA = %d | F16C = %d | AVX512 = %d | NEON = %d | "
             "LLAMAFILE = %d | linear layers: %d int8 (%s), %d ggml repack | custom ops: %s",
             ggml_cpu_has_avx2(), ggml_cpu_has_avx_vnni(), ggml_cpu_has_fma(), ggml_cpu_has_f16c(),
             ggml_cpu_has_avx512(), ggml_cpu_has_neon(), ggml_cpu_has_llamafile(), (int) c->i8.size(),
#if defined(NEXTERA_INT8)
             NEXTERA_INT8_NAME,
#else
             "not built",
#endif
             c->n_repacked,
#if defined(NEXTERA_AVX2)
             "AVX2"
#else
             "scalar"
#endif
    );
    c->sysinfo = info;

    if (params.verbosity > 0) {
        size_t bytes = ggml_backend_buffer_get_size(c->buf_plain);
        if (c->buf_repack) bytes += ggml_backend_buffer_get_size(c->buf_repack);
        for (const auto & kv : c->i8) {
            bytes += kv.second.w.size() + 4 * kv.second.scale.size() + 4 * kv.second.off.size();
        }
        fprintf(stderr, "nexterabertv2: %s | %s | %d layers, n_embd %d | weights %.1f MiB | loaded in %.0f ms\n",
                path, c->ftype.c_str(), hp.n_layer, hp.n_embd, bytes / 1048576.0,
                (ggml_time_us() - t_start) / 1000.0);
        fprintf(stderr, "nexterabertv2: n_threads = %d | %s\n", c->n_threads, c->sysinfo.c_str());
        if (hp.cls != CLS_NONE) {
            fprintf(stderr, "nexterabertv2: classifier: %s, %d labels\n", CLS_NAMES[hp.cls], hp.n_labels);
        }
    }
    return c;
}

void nextera_free(struct nextera_context * c) {
    if (!c) return;
    if (c->galloc) ggml_gallocr_free(c->galloc);
    if (c->backend) ggml_backend_cpu_set_threadpool(c->backend, nullptr);
    if (c->threadpool) ggml_threadpool_free(c->threadpool);
    if (c->buf_plain) ggml_backend_buffer_free(c->buf_plain);
    if (c->buf_repack) ggml_backend_buffer_free(c->buf_repack);
    if (c->ctx_plain) ggml_free(c->ctx_plain);
    if (c->ctx_repack) ggml_free(c->ctx_repack);
    if (c->backend) ggml_backend_free(c->backend);
    delete c;
}

int32_t nextera_n_embd(const struct nextera_context * c)       { return c->hp.n_embd; }
int32_t nextera_n_vocab(const struct nextera_context * c)      { return c->hp.n_vocab; }
int32_t nextera_n_layer(const struct nextera_context * c)      { return c->hp.n_layer; }
int32_t nextera_has_mlm_head(const struct nextera_context * c) { return c->hp.has_mlm ? 1 : 0; }
int32_t nextera_has_pooler(const struct nextera_context * c)   { return c->hp.has_pooler ? 1 : 0; }
int32_t nextera_n_token_types(const struct nextera_context * c) { return c->hp.n_types; }
int32_t nextera_n_labels(const struct nextera_context * c)     { return c->hp.n_labels; }
const char * nextera_classifier_task(const struct nextera_context * c) { return CLS_NAMES[c->hp.cls]; }
const char * nextera_label(const struct nextera_context * c, int32_t i) {
    return i >= 0 && i < (int32_t) c->hp.labels.size() ? c->hp.labels[i].c_str() : "";
}
int32_t nextera_token_cls(const struct nextera_context * c)    { return c->hp.cls_id; }
int32_t nextera_token_sep(const struct nextera_context * c)    { return c->hp.sep_id; }
int32_t nextera_token_pad(const struct nextera_context * c)    { return c->hp.pad_id; }
int32_t nextera_token_mask(const struct nextera_context * c)   { return c->hp.mask_id; }
const char * nextera_tokenizer_json(const struct nextera_context * c) { return c->tokenizer_json.c_str(); }
const char * nextera_ftype(const struct nextera_context * c)          { return c->ftype.c_str(); }
const char * nextera_system_info(const struct nextera_context * c)    { return c->sysinfo.c_str(); }
int32_t nextera_get_n_threads(const struct nextera_context * c)       { return c->n_threads; }
double  nextera_last_ms(const struct nextera_context * c)             { return c->last_ms; }

void nextera_set_n_threads(struct nextera_context * c, int32_t n_threads) {
    reset_threadpool(*c, n_threads);
}

// Not part of the public header: run only the first `n_layers` blocks and return
// the residual stream before out_norm (-1 restores the full model). Used by
// python/verify.py to localise a mismatch against PyTorch.
extern "C" NEXTERA_API void nextera_debug_set_layers(struct nextera_context * c, int32_t n_layers) {
    c->debug_n_layers = n_layers;
}

// Diagnostics (also not in the public header): per-op wall time, as seen by thread 0.
extern "C" NEXTERA_API void nextera_debug_profile(struct nextera_context * c, int32_t enable) {
    c->prof = profiler();
    c->prof.enabled = enable != 0;
}

extern "C" NEXTERA_API void nextera_debug_profile_print(const struct nextera_context * c) {
    const profiler & pr = c->prof;
    if (!pr.calls) return;
    int64_t sum = 0;
    fprintf(stderr, "profile over %lld forward passes (ms per pass):\n", (long long) pr.calls);
    for (int i = 0; i < PROF_COUNT; ++i) {
        sum += pr.us[i];
        fprintf(stderr, "  %-22s %8.3f  %5.1f%%\n", PROF_NAMES[i], pr.us[i] / 1000.0 / pr.calls,
                100.0 * pr.us[i] / pr.total_us);
    }
    fprintf(stderr, "  %-22s %8.3f  %5.1f%%   (ggml ops, graph build, thread sync)\n", "everything else",
            (pr.total_us - sum) / 1000.0 / pr.calls, 100.0 * (pr.total_us - sum) / pr.total_us);
    fprintf(stderr, "  %-22s %8.3f\n", "total", pr.total_us / 1000.0 / pr.calls);
}

static bool check_tokens(const nextera_context & c, const int32_t * tokens, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        if (tokens[i] < 0 || tokens[i] >= c.hp.n_vocab) {
            fprintf(stderr, "nexterabertv2: token id %d out of range\n", tokens[i]);
            return false;
        }
    }
    return true;
}

// Segment ids are only looked at by files that carry segment embeddings; a
// checkpoint whose segment embeddings are all zero is converted without them.
static bool check_types(const nextera_context & c, const int32_t * types, int32_t n) {
    for (int32_t i = 0; types && c.hp.n_types > 0 && i < n; ++i) {
        if (types[i] < 0 || types[i] >= c.hp.n_types) {
            fprintf(stderr, "nexterabertv2: token type id %d out of range\n", types[i]);
            return false;
        }
    }
    return true;
}

enum head_kind { HEAD_NONE, HEAD_POOLER, HEAD_CLASSIFIER };

// One forward pass of the encoder and at most one head.
//   hidden / pooled  as in nextera_encode (HEAD_NONE only)
//   head_out         pooler_output or classifier logits, rows as the graph produces them
static int32_t run_forward(nextera_context * c, const int32_t * tokens, const int32_t * types,
                           const int32_t * lengths, int32_t n_seqs, head_kind head,
                           float * hidden, float * pooled, int32_t normalize, float * head_out) {
    const int64_t t_start = ggml_time_us();
    if (!prepare_batch(*c, lengths, n_seqs)) return 1;
    const int32_t N = c->lay.total, C = c->hp.n_embd;
    if (!check_tokens(*c, tokens, N) || !check_types(*c, types, N)) return 1;
    if (c->hp.n_types == 0) types = nullptr;

    ggml_context * g = new_graph_ctx(*c);
    ggml_cgraph * gf = ggml_new_graph_custom(g, GRAPH_NODES, false);
    ggml_tensor * inp = ggml_new_tensor_1d(g, GGML_TYPE_I32, N);
    ggml_tensor * typ = types ? ggml_new_tensor_1d(g, GGML_TYPE_I32, N) : nullptr;
    ggml_set_input(inp);
    if (typ) ggml_set_input(typ);
    builder b = { *c, g, {} };
    ggml_tensor * out = b.encoder(inp, typ);
    if (head == HEAD_POOLER)     out = b.pooler(out);
    if (head == HEAD_CLASSIFIER) out = b.classifier(out);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    int32_t rc = 0;
    if (!compute(*c, gf)) {
        rc = 2;
    } else {
        ggml_backend_tensor_set(inp, tokens, 0, sizeof(int32_t) * (size_t) N);
        if (typ) ggml_backend_tensor_set(typ, types, 0, sizeof(int32_t) * (size_t) N);
        if (ggml_backend_graph_compute(c->backend, gf) != GGML_STATUS_SUCCESS) {
            rc = 3;
        } else if (head != HEAD_NONE) {
            std::memcpy(head_out, out->data, ggml_nbytes(out));
        } else {
            const float * od = (const float *) out->data;
            if (hidden) std::memcpy(hidden, od, sizeof(float) * (size_t) N * C);
            if (pooled) {
                for (int32_t d = 0; d < n_seqs; ++d) {
                    float * pv = pooled + (size_t) d * C;
                    std::memset(pv, 0, sizeof(float) * C);
                    const int32_t s = c->lay.start[d], n = c->lay.len[d];
                    for (int32_t t = 0; t < n; ++t) axpy_f32(pv, 1.0f, od + (size_t) (s + t) * C, C);
                    float scale = 1.0f / (float) n;
                    if (normalize) {
                        const float nrm = std::sqrt(dot_f32(pv, pv, C));
                        scale = nrm > 0.0f ? 1.0f / nrm : 0.0f;
                    }
                    for (int32_t i = 0; i < C; ++i) pv[i] *= scale;
                }
            }
        }
    }
    ggml_free(g);
    c->last_ms = (ggml_time_us() - t_start) / 1000.0;
    if (c->prof.enabled) {
        c->prof.total_us += ggml_time_us() - t_start;
        c->prof.calls++;
    }
    return rc;
}

int32_t nextera_encode(struct nextera_context * c,
                       const int32_t * tokens, const int32_t * lengths, int32_t n_seqs,
                       float * hidden, float * pooled, int32_t normalize) {
    return run_forward(c, tokens, nullptr, lengths, n_seqs, HEAD_NONE, hidden, pooled, normalize, nullptr);
}

int32_t nextera_encode_segments(struct nextera_context * c,
                                const int32_t * tokens, const int32_t * token_types,
                                const int32_t * lengths, int32_t n_seqs,
                                float * hidden, float * pooled, int32_t normalize) {
    return run_forward(c, tokens, token_types, lengths, n_seqs, HEAD_NONE, hidden, pooled, normalize, nullptr);
}

int32_t nextera_pooler_output(struct nextera_context * c,
                              const int32_t * tokens, const int32_t * token_types,
                              const int32_t * lengths, int32_t n_seqs, float * out) {
    if (!c->hp.has_pooler) {
        fprintf(stderr, "nexterabertv2: this file has no pooler\n");
        return 1;
    }
    return run_forward(c, tokens, token_types, lengths, n_seqs, HEAD_POOLER, nullptr, nullptr, 0, out);
}

int32_t nextera_classify(struct nextera_context * c,
                         const int32_t * tokens, const int32_t * token_types,
                         const int32_t * lengths, int32_t n_seqs, float * logits) {
    if (c->hp.cls == CLS_NONE) {
        fprintf(stderr, "nexterabertv2: this file has no classifier head\n");
        return 1;
    }
    return run_forward(c, tokens, token_types, lengths, n_seqs, HEAD_CLASSIFIER, nullptr, nullptr, 0, logits);
}

int32_t nextera_mlm_logits(struct nextera_context * c,
                           const int32_t * tokens, int32_t n_tokens,
                           const int32_t * positions, int32_t n_pos,
                           float * logits) {
    const int64_t t_start = ggml_time_us();
    if (!c->hp.has_mlm) {
        fprintf(stderr, "nexterabertv2: this file has no MLM head\n");
        return 1;
    }
    if (n_pos <= 0 || !prepare_batch(*c, &n_tokens, 1) || !check_tokens(*c, tokens, n_tokens)) return 1;
    for (int32_t i = 0; i < n_pos; ++i) {
        if (positions[i] < 0 || positions[i] >= n_tokens) return 1;
    }

    ggml_context * g = new_graph_ctx(*c);
    ggml_cgraph * gf = ggml_new_graph_custom(g, GRAPH_NODES, false);
    ggml_tensor * inp = ggml_new_tensor_1d(g, GGML_TYPE_I32, n_tokens);
    ggml_tensor * pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, n_pos);
    ggml_set_input(inp);
    ggml_set_input(pos);
    builder b = { *c, g, {} };
    // dense -> GELU -> LayerNorm (no bias) -> tied decoder + bias, on the selected rows only
    ggml_tensor * h = b.transform("mlm.", b.of(ggml_get_rows(g, b.encoder(inp), pos)));
    const bool untied = c->tensors.count("mlm.decoder.weight") > 0;
    ggml_tensor * out = ggml_add(g, b.linear(untied ? "mlm.decoder.weight" : "embedding.weight", b.of(h)),
                                 b.w("mlm.bias"));
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    int32_t rc = 0;
    if (!compute(*c, gf)) {
        rc = 2;
    } else {
        ggml_backend_tensor_set(inp, tokens, 0, sizeof(int32_t) * (size_t) n_tokens);
        ggml_backend_tensor_set(pos, positions, 0, sizeof(int32_t) * (size_t) n_pos);
        if (ggml_backend_graph_compute(c->backend, gf) != GGML_STATUS_SUCCESS) {
            rc = 3;
        } else {
            std::memcpy(logits, out->data, sizeof(float) * (size_t) n_pos * c->hp.n_vocab);
        }
    }
    ggml_free(g);
    c->last_ms = (ggml_time_us() - t_start) / 1000.0;
    if (c->prof.enabled) {
        c->prof.total_us += ggml_time_us() - t_start;
        c->prof.calls++;
    }
    return rc;
}
