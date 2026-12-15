// MIT. Dense prompt processing in the existing per-thread tiled workspace.
// Never change the original GGUF bytes or the order of floating-point slabs.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

static bool pm_stripe_active() {
    static const bool enabled = [] {
        const char *s = std::getenv("PAGEMOE_STRIPE");
        return s && std::strcmp(s,"1")==0;
    }();
    return enabled;
}

#if defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
#define PM_TILE_VNNI 1
// Fold a 16-value group's integer scale into its unsigned byte codes once.
// q2 products are in [0,45]. q3 products are in [-124,128]. Shifting
// by 124 lets both use the same u8*s8 dot without saturation.
template<int Bits>
static inline void pm_fold(tiled_tile_src0 &a, int nr) {
    static_assert(Bits==2 || Bits==3);
    for (int r=0; r<nr; ++r) {
        for (int s=0; s<16; s+=4) {
            uint8_t *q=a.q+256*r+16*s;
            const __m512i groups=_mm512_broadcast_i32x4(
                _mm_loadu_si128((const __m128i *)(a.scales+16*r+s)));
            const __m512i scale=_mm512_permutexvar_epi32(
                _mm512_setr_epi32(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3),groups);
            const __m512i bytes=_mm512_load_si512(q);
            __m512i folded;
            if constexpr (Bits==2) {
                // Adjacent products cannot carry from the low to the high byte.
                folded=_mm512_mullo_epi16(bytes,_mm512_or_si512(scale,_mm512_slli_epi32(scale,16)));
            } else {
                const __m512i lo=_mm512_set1_epi16(255);
                const __m512i bias=_mm512_set1_epi16(4);
                const __m512i shift=_mm512_set1_epi16(124);
                const __m512i k=_mm512_shufflelo_epi16(_mm512_shufflehi_epi16(scale,0),0);
                const __m512i even=_mm512_sub_epi16(_mm512_and_si512(bytes,lo),bias);
                const __m512i odd=_mm512_sub_epi16(_mm512_srli_epi16(bytes,8),bias);
                folded=_mm512_or_si512(_mm512_add_epi16(shift,_mm512_mullo_epi16(even,k)),
                            _mm512_slli_epi16(_mm512_add_epi16(shift,_mm512_mullo_epi16(odd,k)),8));
            }
            _mm512_store_si512(q,folded);
        }
    }
}

template<int Bits>
static inline void pm_band(const tiled_tile_src0 &a, const tiled_tile_src1 &b,
                           int i, int j, float *out, int stride) {
    constexpr int groups=Bits==4 ? 8 : 16;
    constexpr int words=64/groups;
    __m512i sums[8]={}, mins[8]={};
    const int8_t *p=b.q+j*256;
    auto code=[&](int k) {
        return _mm512_load_si512(p+256*(k%16)+64*(k/16));
    };
    auto weight=[&](int r,int k) {
        int32_t v;
        std::memcpy(&v,a.q+(i+r)*256+4*k,4);
        return _mm512_set1_epi32(v);
    };
    if constexpr (Bits==2 || Bits==3) {
        for (int k=0;k<64;++k) {
            const __m512i y=code(k);
#pragma GCC unroll 8
            for (int r=0;r<8;++r)
                sums[r]=_mm512_dpbusd_epi32(sums[r],weight(r,k),y);
        }
        if constexpr (Bits==3) {
            __m512i z=_mm512_setzero_si512();
            for (int s=0;s<16;s++) z=_mm512_add_epi32(z,_mm512_load_si512(b.bsums+256*s+j));
            z=_mm512_mullo_epi32(z,_mm512_set1_epi32(124));
            for (int r=0;r<8;r++) sums[r]=_mm512_sub_epi32(sums[r],z);
        }
    } else {
        for (int s=0;s<groups;++s) {
            __m512i part[8]={};
#pragma GCC unroll 8
            for (int k=0;k<words;++k) {
                const __m512i y=code(s*words+k);
#pragma GCC unroll 8
                for (int r=0;r<8;++r)
                    part[r]=_mm512_dpbusd_epi32(part[r],weight(r,s*words+k),y);
            }
            if constexpr (Bits==6) {
                const __m512i correction=_mm512_slli_epi32(_mm512_load_si512(b.bsums+256*s+j),5);
                for (int r=0;r<8;++r) part[r]=_mm512_sub_epi32(part[r],correction);
            }
#pragma GCC unroll 8
            for (int r=0;r<8;++r) {
                const __m512i sc=_mm512_set1_epi32(a.scales[(i+r)*groups+s]);
                sums[r]=_mm512_add_epi32(sums[r],_mm512_mullo_epi32(part[r],sc));
            }
        }
    }
    if constexpr (Bits==2 || Bits==4) {
        // Each activation sum fits in signed 16 bits, even for 32 values.
        for (int s=0;s<groups;s+=2) {
            auto total=[&](int index) {
                const int32_t *base=b.bsums+256*index*(16/groups)+j;
                __m512i v=_mm512_load_si512(base);
                if constexpr (Bits==4) v=_mm512_add_epi32(v,_mm512_load_si512(base+256));
                return v;
            };
            const __m512i both=_mm512_or_si512(
                _mm512_and_si512(total(s),_mm512_set1_epi32(65535)),_mm512_slli_epi32(total(s+1),16));
#pragma GCC unroll 8
            for (int r=0;r<8;++r) {
                const int32_t *m=a.mins+(i+r)*groups+s;
                mins[r]=_mm512_dpwssd_epi32(mins[r],both,_mm512_set1_epi32(m[0]|(m[1]<<16)));
            }
        }
    }
    const __m512 dy=_mm512_load_ps(b.d+j);
    for (int r=0;r<8;++r) {
        __m512 value=_mm512_mul_ps(_mm512_cvtepi32_ps(sums[r]),_mm512_set1_ps(a.d[i+r]));
        if constexpr (Bits==2 || Bits==4)
            value=_mm512_fnmadd_ps(_mm512_set1_ps(a.dmin[i+r]),_mm512_cvtepi32_ps(mins[r]),value);
        float *dest=out+(i+r)*stride+j;
        _mm512_store_ps(dest,_mm512_add_ps(_mm512_load_ps(dest),_mm512_mul_ps(value,dy)));
    }
}
#else
#define PM_TILE_VNNI 0
#if defined(__AVX2__) && defined(__FMA__)
#include "stripe_avx2_lab.h"
#endif
#endif

// Match upstream's fixed 16x16 microtile, compact only the active accumulator.
// On AVX2 retain upstream's epilogue and integer grouping exactly.
template<int Bits,int Sub,bool HasMin,int Bias,bool Act>
static inline void pm_window(tiled_ws &ws,int nr,int nc,int stride) {
#if !PM_TILE_VNNI && defined(__AVX2__) && defined(__FMA__)
    constexpr bool panel=Bits==2 || Bits==4;
    if constexpr (panel) pm_transposed<Bits>(ws,nr,stride,stride);
#else
    constexpr bool panel=false;
#endif
    static thread_local bool seen=false;
    if (!seen) {
        seen=true;
        std::fprintf(stderr,"\nPMTILE %d %d\n",Bits,panel?2:PM_TILE_VNNI);
    }
    if constexpr (panel) return;
#if PM_TILE_VNNI
    if constexpr (Bits==2 || Bits==3) pm_fold<Bits>(ws.src0,nr);
#else
    tiled_repack_src0<Sub>(&ws.src0,nr,1,Bias,Act);
#endif
    for (int j=0;j<nc;j+=16) {
        tiled_repack_src1(&ws.src1,j,1,Act);
        for (int i=0;i<nr;i+=16) {
#if PM_TILE_VNNI
            pm_band<Bits>(ws.src0,ws.src1,i,j,ws.acc,stride);
            pm_band<Bits>(ws.src0,ws.src1,i+8,j,ws.acc,stride);
#else
            tiled_run_microtile<Sub,HasMin,Bias,Act>(ws.src0,ws.src1,i,j,1,0,ws.acc,stride);
#endif
        }
    }
}
