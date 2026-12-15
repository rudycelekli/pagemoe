// PageMoE, MIT. Included at the end of the pinned x86 quants.c.
// One weight row, two contiguous Q8_K activation columns. Preserve the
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

// The activation stride is in bytes. Bit width is constant in each specialization.
static inline void pm_pair_inner(int bits, int n, const void *vx, const void *vy, size_t stride,
                                  float *out0, float *out1) {
    const block_q8_K *a = vy;
    const block_q8_K *b = (const block_q8_K *)((const char *)vy+stride);
    __m256 u = _mm256_setzero_ps(), v = u;
    __m128 mu = _mm_setzero_ps(), mv = mu;
    for (int i=0; i<n/QK_K; ++i) {
        __m256i sa = _mm256_setzero_si256(), sb = sa;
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
#define PM_MIN4(y,acc) do { \
                const __m256i sums = pm_load(y[i].bsums); \
                const __m128i p = _mm_hadd_epi16(_mm256_castsi256_si128(sums),_mm256_extracti128_si256(sums,1)); \
                acc = _mm_fmadd_ps(_mm_set1_ps(neg*y[i].d),_mm_cvtepi32_ps(_mm_madd_epi16(mins,p)),acc); \
            } while (0)
            PM_MIN4(a,mu);
            PM_MIN4(b,mv);
#undef PM_MIN4
        } else if (bits==2) {
            const block_q2_K *x = (const block_q2_K *)vx+i;
            low = x->qs;
            d = GGML_CPU_FP16_TO_FP32(x->d);
            const __m128i both = _mm_loadu_si128((const __m128i *)x->scales);
            scales = _mm_and_si128(both,_mm_set1_epi8(15));
            const __m256i mins = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(both,4),_mm_set1_epi8(15)));
            const float neg = -GGML_CPU_FP16_TO_FP32(x->dmin);
            u = pm_fma(u,neg*a[i].d,_mm256_madd_epi16(mins,pm_load(a[i].bsums)));
            v = pm_fma(v,neg*b[i].d,_mm256_madd_epi16(mins,pm_load(b[i].bsums)));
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
            sa = _mm256_slli_epi32(_mm256_madd_epi16(sm,pm_load(a[i].bsums)),5);
            sb = _mm256_slli_epi32(_mm256_madd_epi16(sm,pm_load(b[i].bsums)),5);
            sa = _mm256_sub_epi32(_mm256_setzero_si256(),sa);
            sb = _mm256_sub_epi32(_mm256_setzero_si256(),sb);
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
            const __m256i ya = pm_load(a[i].qs+32*j);
            const __m256i yb = pm_load(b[i].qs+32*j);
            __m256i pa = _mm256_maddubs_epi16(w,ya);
            __m256i pb = _mm256_maddubs_epi16(w,yb);
            if (bits==3) {
                const __m256i mask = pm_load(((const block_q3_K *)vx)[i].hmask);
                const __m256i neg = _mm256_andnot_si256(_mm256_srli_epi16(mask,j),_mm256_set1_epi8(1));
                const __m256i high = _mm256_slli_epi16(neg,2);
                pa = _mm256_sub_epi16(pa,_mm256_maddubs_epi16(high,ya));
                pb = _mm256_sub_epi16(pb,_mm256_maddubs_epi16(high,yb));
            }
            sa = pm_acc(sa,scale,pa);
            sb = pm_acc(sb,scale,pb);
        }
        u = pm_fma(u,d*a[i].d,sa);
        v = pm_fma(v,d*b[i].d,sb);
    }
    *out0 = hsum_float_8(u);
    *out1 = hsum_float_8(v);
    if (bits==4) {
        mu = _mm_add_ps(mu,_mm_movehl_ps(mu,mu));
        mv = _mm_add_ps(mv,_mm_movehl_ps(mv,mv));
        *out0 += _mm_cvtss_f32(_mm_add_ss(mu,_mm_movehdup_ps(mu)));
        *out1 += _mm_cvtss_f32(_mm_add_ss(mv,_mm_movehdup_ps(mv)));
    }
}

void pm_pair_dot(int bits, int n, const void *x, const void *y, size_t stride, float *a, float *b) {
#define PM_CASE(k) case k: pm_pair_inner(k,n,x,y,stride,a,b); break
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
