// PageMoE, MIT. Included at the end of the pinned x86 quants.c.
// One weight row, two or four strided Q8_K activation columns. Preserve the
// upstream 8-lane integer grouping, FMA order and final float reduction.
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

static inline __m256i pm_load(const void *p) {
    return _mm256_loadu_si256((const __m256i *)p);
}

static inline __m256i pm_acc(__m256i sum, __m256i scale, __m256i pairs) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpwssd_epi32(sum,scale,pairs);
#elif defined(__AVXVNNI__) && defined(__GNUC__) && __GNUC__ >= 12
    return _mm256_dpwssd_avx_epi32(sum,scale,pairs);
#else
    return _mm256_add_epi32(sum,_mm256_madd_epi16(scale,pairs));
#endif
}

static inline __m256 pm_fma(__m256 acc, float factor, __m256i dot) {
    return _mm256_fmadd_ps(_mm256_set1_ps(factor),_mm256_cvtepi32_ps(dot),acc);
}

// Both width and bit depth are compile-time constants at each call site.
// A separate accumulator per token keeps the original order of every FMA.
static inline __attribute__((always_inline)) void pm_columns_inner(
        int bits, int width, int n, const void *vx, const void *vy, size_t stride, float *out) {
    const block_q8_K *y[4];
    __m256 acc[4];
    __m128 bias[4];
    for (int c=0; c<width; ++c) {
        y[c] = (const block_q8_K *)((const char *)vy+c*stride);
        acc[c] = _mm256_setzero_ps();
        bias[c] = _mm_setzero_ps();
    }
    for (int i=0; i<n/QK_K; ++i) {
        __m256i sums[4];
        for (int c=0; c<width; ++c) sums[c] = _mm256_setzero_si256();
        __m128i scales;
        const uint8_t *low;
        float d;
        if (bits==4) {
            const block_q4_K *x = (const block_q4_K *)vx+i;
            d = GGML_CPU_FP16_TO_FP32(x->d);
            low = x->qs;
            // Decode 8 six-bit scales and 8 minima. Read exactly 12 bytes.
            uint32_t m[3];
            memcpy(m,x->scales,sizeof(m));
            const uint32_t lo6=0x3f3f3f3f, lo4=0x0f0f0f0f, lo2=0x03030303;
            const __m128i raw = _mm_set_epi32(
                ((m[2]>>4)&lo4)|(((m[1]>>6)&lo2)<<4),m[1]&lo6,
                (m[2]&lo4)|(((m[0]>>6)&lo2)<<4),m[0]&lo6);
            scales = _mm_cvtepu8_epi16(raw);
            const __m128i mins = _mm_cvtepu8_epi16(_mm_srli_si128(raw,8));
            const float neg = -GGML_CPU_FP16_TO_FP32(x->dmin);
            for (int c=0; c<width; ++c) {
                const __m256i bs = pm_load(y[c][i].bsums);
                const __m128i p = _mm_hadd_epi16(_mm256_castsi256_si128(bs),_mm256_extracti128_si256(bs,1));
                bias[c] = _mm_fmadd_ps(_mm_set1_ps(neg*y[c][i].d),_mm_cvtepi32_ps(_mm_madd_epi16(mins,p)),bias[c]);
            }
        } else if (bits==2) {
            const block_q2_K *x = (const block_q2_K *)vx+i;
            low = x->qs;
            d = GGML_CPU_FP16_TO_FP32(x->d);
            const __m128i both = _mm_loadu_si128((const __m128i *)x->scales);
            scales = _mm_and_si128(both,_mm_set1_epi8(15));
            const __m256i mins = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(both,4),_mm_set1_epi8(15)));
            const float neg = -GGML_CPU_FP16_TO_FP32(x->dmin);
            for (int c=0; c<width; ++c)
                acc[c] = pm_fma(acc[c],neg*y[c][i].d,_mm256_madd_epi16(mins,pm_load(y[c][i].bsums)));
        } else if (bits==3) {
            const block_q3_K *x = (const block_q3_K *)vx+i;
            low = x->qs;
            d = GGML_CPU_FP16_TO_FP32(x->d);
            uint32_t m[3];
            memcpy(m,x->scales,sizeof(m));
            const uint32_t mask=0x0f0f0f0f, top=0x03030303;
            scales = _mm_sub_epi8(_mm_set_epi32(
                ((m[1]>>4)&mask)|(((m[2]>>6)&top)<<4),
                ((m[0]>>4)&mask)|(((m[2]>>4)&top)<<4),
                (m[1]&mask)|(((m[2]>>2)&top)<<4),
                (m[0]&mask)|((m[2]&top)<<4)),_mm_set1_epi8(32));
        } else {
            const block_q6_K *x = (const block_q6_K *)vx+i;
            low = x->ql;
            d = GGML_CPU_FP16_TO_FP32(x->d);
            scales = _mm_loadu_si128((const __m128i *)x->scales);
            const __m256i sm = _mm256_cvtepi8_epi16(scales);
            for (int c=0; c<width; ++c) {
                const __m256i base = _mm256_madd_epi16(sm,pm_load(y[c][i].bsums));
                sums[c] = _mm256_sub_epi32(_mm256_setzero_si256(),_mm256_slli_epi32(base,5));
            }
        }
#pragma GCC unroll 8
        for (int j=0; j<8; ++j) {
            __m256i w,scale;
            if (bits==4) {
                w = _mm256_and_si256(_mm256_srli_epi16(pm_load(low+32*(j/2)),4*(j%2)),_mm256_set1_epi8(15));
                scale = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(scales),get_scale_shuffle_k4(j));
            } else {
                const __m128i lane = _mm_shuffle_epi8(scales,get_scale_shuffle(j));
                scale = _mm256_cvtepi8_epi16(lane);
                if (bits==6) {
                    const __m256i l = pm_load(low+32*(2*(j/4)+j%2));
                    const __m256i h = pm_load(((const block_q6_K *)vx)[i].qh+32*(j/4));
                    w = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(l,4*((j/2)%2)),_mm256_set1_epi8(15)),
                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h,2*(j%4)),_mm256_set1_epi8(3)),4));
                } else {
                    w = _mm256_and_si256(_mm256_srli_epi16(pm_load(low+32*(j/4)),2*(j%4)),_mm256_set1_epi8(3));
                }
            }
            __m256i high;
            if (bits==3) {
                const __m256i mask = pm_load(((const block_q3_K *)vx)[i].hmask);
                const __m256i neg = _mm256_andnot_si256(_mm256_srli_epi16(mask,j),_mm256_set1_epi8(1));
                high = _mm256_slli_epi16(neg,2);
            }
#pragma GCC unroll 4
            for (int c=0; c<width; ++c) {
                const __m256i activation = pm_load(y[c][i].qs+32*j);
                __m256i pairs = _mm256_maddubs_epi16(w,activation);
                if (bits==3) pairs = _mm256_sub_epi16(pairs,_mm256_maddubs_epi16(high,activation));
                sums[c] = pm_acc(sums[c],scale,pairs);
            }
        }
        for (int c=0; c<width; ++c)
            acc[c] = pm_fma(acc[c],d*y[c][i].d,sums[c]);
    }
    for (int c=0; c<width; ++c) {
        out[c] = hsum_float_8(acc[c]);
        if (bits==4) {
            const __m128 t = _mm_add_ps(bias[c],_mm_movehl_ps(bias[c],bias[c]));
            out[c] += _mm_cvtss_f32(_mm_add_ss(t,_mm_movehdup_ps(t)));
        }
    }
}

void pm_columns_dot(int bits, int width, int n, const void *x, const void *y, size_t stride, float *out) {
#define PM_CASE(k) case k: \
    if (width==4) pm_columns_inner(k,4,n,x,y,stride,out); \
    else if (width==2) pm_columns_inner(k,2,n,x,y,stride,out); \
    else abort(); \
    break
    switch (bits) {
        PM_CASE(2);
        PM_CASE(3);
        PM_CASE(4);
        PM_CASE(6);
        default: abort();
    }
#undef PM_CASE
}
#endif
