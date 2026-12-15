// Experimental 4-row by 8-prompt AVX2 kernel for the differential lab only.
// Accepts the standard upstream unpacked Q2_K / Q4_K and signed Q8_K tiles.
#pragma once
#include <cstring>

template<int Bits>
static inline void pm_transposed(tiled_ws &w,int nr,int nc,int stride) {
    static_assert(Bits==2 || Bits==4);
    constexpr int sub=Bits==2 ? 16 : 32;
    constexpr int groups=256/sub;
    constexpr int words=sub/4;
    auto &a=w.src0;
    auto &b=w.src1;
    for (int j=0;j<nc;j+=8) {
        // Transpose eight columns in 4-byte units. Reuse each panel across rows.
        alignas(32) int32_t panel[64][8];
        for (int t=0;t<8;t++)
            for (int k=0;k<64;k++)
                std::memcpy(&panel[k][t],b.q+256*(j+t)+4*k,4);
        __m256i totals[groups/2];
        for (int s=0;s<groups;s+=2) {
            auto total=[&](int ix) {
                const int32_t *p=b.bsums+256*ix*(sub/16)+j;
                __m256i x=_mm256_load_si256((const __m256i *)p);
                if constexpr (Bits==4) x=_mm256_add_epi32(x,_mm256_load_si256((const __m256i *)(p+256)));
                return x;
            };
            totals[s/2]=_mm256_or_si256(_mm256_and_si256(total(s),_mm256_set1_epi32(65535)),
                                         _mm256_slli_epi32(total(s+1),16));
        }
        for (int i=0;i<nr;i+=4) {
            __m256i acc[4]={};
            for (int s=0;s<groups;s++) {
                __m256i partial[4]={};
                // One signed 16-bit lane collects half of one scale group.
                // At most 16 * 15 * 128 = 30720, including every partial sum.
#pragma GCC unroll 8
                for (int k=0;k<words;k++) {
                    const __m256i y=_mm256_load_si256((const __m256i *)panel[s*words+k]);
#pragma GCC unroll 4
                    for (int r=0;r<4;r++) {
                        int32_t v;
                        std::memcpy(&v,a.q+256*(i+r)+s*sub+4*k,4);
                        __m256i p=_mm256_maddubs_epi16(_mm256_set1_epi32(v),y);
                        partial[r]=_mm256_add_epi16(partial[r],p);
                    }
                }
#pragma GCC unroll 4
                for (int r=0;r<4;r++) {
                    __m256i scale=_mm256_set1_epi16(int16_t(a.scales[(i+r)*groups+s]));
                    acc[r]=_mm256_add_epi32(acc[r],_mm256_madd_epi16(partial[r],scale));
                }
            }
            __m256i mins[4]={};
            for (int s=0;s<groups;s+=2) {
#pragma GCC unroll 4
                for (int r=0;r<4;r++) {
                    const int32_t *m=a.mins+(i+r)*groups+s;
                    __m256i pair=_mm256_set1_epi32(m[0]|(m[1]<<16));
                    mins[r]=_mm256_add_epi32(mins[r],_mm256_madd_epi16(totals[s/2],pair));
                }
            }
            for (int r=0;r<4;r++) {
                __m256 v=_mm256_mul_ps(_mm256_set1_ps(a.d[i+r]),_mm256_cvtepi32_ps(acc[r]));
                v=_mm256_fnmadd_ps(_mm256_set1_ps(a.dmin[i+r]),_mm256_cvtepi32_ps(mins[r]),v);
                float *dest=w.acc+(i+r)*stride+j;
                _mm256_store_ps(dest,_mm256_fmadd_ps(v,_mm256_load_ps(b.d+j),_mm256_load_ps(dest)));
            }
        }
    }
}
