// Process up to eight prompt positions per packed weight scan. The four lanes
// preserve the original j%4 accumulators, including the pairwise reduction.
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
typedef float32x4_t lanes;
static inline lanes decode4(const uint8_t *q, int bits, float scale, float bias) {
    // Unaligned packed words contain four little-endian codes.
    uint32_t word;
    if (bits == 4) {
        uint16_t half;
        memcpy(&half, q, sizeof(half));
        word = half;
    } else {
        memcpy(&word, q, sizeof(word));
    }
    int32x4_t shifts = bits == 4 ? (int32x4_t){0,-4,-8,-12} : (int32x4_t){0,-8,-16,-24};
    uint32x4_t codes = vandq_u32(vshlq_u32(vdupq_n_u32(word), shifts),
                                 vdupq_n_u32(bits == 4 ? 15 : 255));
    return vfmaq_n_f32(vdupq_n_f32(bias), vcvtq_f32_u32(codes), scale);
}

static inline lanes accumulate4(lanes a, lanes w, const float *x) {
    // Keep multiplication and reduction separate, as in the original Clang loop.
    float32x4_t product = vmulq_f32(vld1q_f32(x), w);
    return vaddq_f32(a, product);
}

static inline float reduce4(lanes a) {
    float32x2_t p = vpadd_f32(vget_low_f32(a), vget_high_f32(a));
    return vget_lane_f32(p, 0) + vget_lane_f32(p, 1);
}
#elif defined(__SSE2__) && (defined(__x86_64__) || defined(_M_X64))
#include <emmintrin.h>
// Unpack four adjacent codes without scalar float conversions. Keep the
// original four accumulator lanes and the same final pairwise association.
typedef __m128 lanes;
static inline lanes decode4(const uint8_t *q, int bits, float scale, float bias) {
    uint32_t word = 0;
    if (bits == 4) memcpy(&word, q, 2);
    else memcpy(&word, q, 4);
    __m128i bytes = _mm_cvtsi32_si128((int)word);
    if (bits == 4) {
        bytes = _mm_unpacklo_epi8(bytes, _mm_srli_epi16(bytes, 4));
        bytes = _mm_and_si128(bytes, _mm_set1_epi8(15));
    }
    __m128i lo = _mm_unpacklo_epi8(bytes, _mm_setzero_si128());
    lanes codes = _mm_cvtepi32_ps(_mm_unpacklo_epi16(lo, _mm_setzero_si128()));
    return _mm_add_ps(_mm_set1_ps(bias), _mm_mul_ps(_mm_set1_ps(scale), codes));
}
static inline lanes accumulate4(lanes a, lanes w, const float *x) {
    return _mm_add_ps(a, _mm_mul_ps(w, _mm_loadu_ps(x)));
}
static inline float reduce4(lanes a) {
    lanes pairs = _mm_add_ps(a, _mm_shuffle_ps(a,a,_MM_SHUFFLE(2,3,0,1)));
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_movehl_ps(pairs,pairs)));
}
#else
typedef struct { float v[4]; } lanes;
static inline lanes decode4(const uint8_t *q, int bits, float scale, float bias) {
    lanes w;
    for (int i=0; i<4; i++) {
        int code = bits == 8 ? q[i] : (q[i/2] >> (4*(i%2))) & 15;
        w.v[i] = bias + scale*code;
    }
    return w;
}
static inline lanes accumulate4(lanes a, lanes w, const float *x) {
    for (int i=0; i<4; i++) a.v[i] += x[i]*w.v[i];
    return a;
}
static inline float reduce4(lanes a) {
    return (a.v[0]+a.v[1]) + (a.v[2]+a.v[3]);
}
#endif

static inline void tile_rows(const AffineTask *task, size_t lo, size_t hi,
                             int batch, int bits) {
    const size_t n=task->n;
    const uint8_t *q=task->packed + lo*(bits==8 ? n : n/2);
    const uint8_t *sc=task->scales + lo*(n/32), *bs=task->biases + lo*(n/32);
    for (size_t i=lo; i<hi; i++) {
        float sums[8] = {0};
        for (size_t j=0; j<n; j+=64) {
            float scale=task->fp16 ? half_value(sc) : bf16(sc);
            float bias=task->fp16 ? half_value(bs) : bf16(bs);
            sc+=2; bs+=2;
            lanes acc[8] = {0};
            for (int k=0; k<64; k+=4) {
                lanes w=decode4(q, bits, scale, bias);
                q+=bits/2;
                for (int r=0; r<batch; r++)
                    acc[r]=accumulate4(acc[r], w, task->input + r*n + j + k);
            }
            for (int r=0; r<batch; r++) sums[r]+=reduce4(acc[r]);
        }
        for (int r=0; r<batch; r++) task->output[r*task->rows+i]=sums[r];
    }
}

// The common cases have constant loop bounds so the compiler can keep lane
// accumulators in registers. Any shorter final tile uses the same layout.
static void tile_eight(void *context, size_t index) {
    const AffineTask *task=context;
#if (!defined(__aarch64__) || !defined(__ARM_NEON)) && !defined(__SSE2__)
    if (task->batch==1) {
        affine_rows(context,index);
        return;
    }
#endif
    const size_t block=task->rows/task->parts;
    const size_t lo=index*block, hi=index+1==task->parts ? task->rows : lo+block;
    if (task->bits==4) {
        if (task->batch==8) tile_rows(task,lo,hi,8,4);
        else if (task->batch==1) tile_rows(task,lo,hi,1,4);
        else if (task->batch==2) tile_rows(task,lo,hi,2,4);
        else if (task->batch==3) tile_rows(task,lo,hi,3,4);
        else if (task->batch==4) tile_rows(task,lo,hi,4,4);
        else if (task->batch==5) tile_rows(task,lo,hi,5,4);
        else if (task->batch==6) tile_rows(task,lo,hi,6,4);
        else if (task->batch==7) tile_rows(task,lo,hi,7,4);
        else tile_rows(task,lo,hi,task->batch,4);
    } else {
        if (task->batch==8) tile_rows(task,lo,hi,8,8);
        else if (task->batch==1) tile_rows(task,lo,hi,1,8);
        else if (task->batch==2) tile_rows(task,lo,hi,2,8);
        else if (task->batch==3) tile_rows(task,lo,hi,3,8);
        else if (task->batch==4) tile_rows(task,lo,hi,4,8);
        else if (task->batch==5) tile_rows(task,lo,hi,5,8);
        else if (task->batch==6) tile_rows(task,lo,hi,6,8);
        else if (task->batch==7) tile_rows(task,lo,hi,7,8);
        else tile_rows(task,lo,hi,task->batch,8);
    }
}

// Keep one packed row block live across several groups of prompt positions.
// Each group gets at most eight accumulators. Read boundaries stay unchanged.
static void tiled_rows(void *context, size_t index) {
    const AffineTask *task = context;
    if (task->batch <= 8) {
        tile_eight(context,index);
        return;
    }
    for (int start=0; start<task->batch; start+=8) {
        AffineTask block = *task;
        block.input += start*task->n;
        block.output += start*task->rows;
        block.batch = task->batch-start < 8 ? task->batch-start : 8;
        tile_eight(&block,index);
    }
}
