// Differential test with upstream's real tile repacking and math.
#include "tiled-kernel.h"
#include "stripe_tile.h"
#include <cstdint>

#ifdef PM_AVX2_LAB
#include "stripe_avx2_lab.h"
#include <chrono>
#include <algorithm>

// Time the post-unpack loops. One hot slab, repacking included, no model IO.
// Use separate, warmed buffers with the same stride and alternate order.
template<int Bits,int Sub>
static void measure() {
    static tiled_ws a,b;
    for (int x=0;x<256;x++) {
        a.src0.d[x]=a.src1.d[x]=.01f;
        a.src0.dmin[x]=.02f;
        for (int y=0;y<256/Sub;y++) {
            int ix=x*(256/Sub)+y;
            a.src0.scales[ix]=(x+y)%64;
            a.src0.mins[ix]=(x+2*y)%16;
            if constexpr (Bits==2) a.src0.scales[ix]%=16;
        }
        for (int k=0;k<256;k++) {
            int v=(x*7+k*13)%256-128;
            a.src0.q[x*256+k]=(x+k)%(1<<Bits);
            a.src1.q[x*256+k]=int8_t(v);
            a.src1.bsums[x+256*(k/16)]+=v;
        }
    }
    b=a;
    for (int nc:{32,144,256}) {
        auto time=[&](bool lab) {
            using clock=std::chrono::steady_clock;
            auto t=clock::now();
            const int iterations=4096/nc;
            for (int n=0;n<iterations;n++) {
                if (lab) {
                    pm_transposed<Bits>(b,256,nc,256);
                } else {
                    tiled_repack_src0<Sub>(&a.src0,256,1,0,false);
                    for (int j=0;j<nc;j+=16) {
                        tiled_repack_src1(&a.src1,j,1,false);
                        for (int i=0;i<256;i+=16)
                            tiled_run_microtile<Sub,true,0,false>(a.src0,a.src1,i,j,1,0,a.acc,256);
                    }
                }
            }
            return std::chrono::duration<double,std::micro>(clock::now()-t).count()/iterations;
        };
        for (int n=-2;n<12;n++) {
            double first=time(n%2!=0);
            double second=time(n%2==0);
            if (std::memcmp(a.acc,b.acc,sizeof(a.acc))) std::abort();
            if (n>=0) std::printf("AVX2LAB q%d %d %d %.3f %.3f\n",Bits,nc,n,n%2?second:first,n%2?first:second);
        }
    }
}
#endif

static uint32_t state = 0x597441;
static int pick(int n) {
    state ^= state<<13;
    state ^= state>>17;
    state ^= state<<5;
    return int(state%uint32_t(n));
}

template<int Bits,int Sub,bool HasMin,int Bias,bool Act>
static void test() {
    static tiled_ws w,ref;
#ifdef PM_AVX2_LAB
    static tiled_ws lab;
#endif
    constexpr int groups=256/Sub;
    for (int test=0;test<32;test++) {
        const int nr=16*(1+test%3);
        const int nc=17+pick(240);
        const int stride=(nc+15)&~15;
        std::memset(w.acc,0,sizeof(w.acc));
        std::memset(ref.acc,0,sizeof(ref.acc));
#ifdef PM_AVX2_LAB
        std::memset(lab.acc,0,sizeof(lab.acc));
#endif
        for (int k=0;k<4;k++) {
            for (int i=0;i<nr;i++) {
                w.src0.d[i]=(pick(501)-250)/17493.f;
                w.src0.dmin[i]=pick(512)/12287.f;
                for (int s=0;s<groups;s++) {
                    int idx=i*groups+s;
                    int n=Bits==2?16:Bits==6?256:64;
                    int scale=pick(n)-(HasMin?0:n/2);
                    if (Bits==3 && k==0) scale=i%2 ? -32 : 31;
                    w.src0.scales[idx]=scale;
                    w.src0.mins[idx]=pick(n);
                }
                for (int t=0;t<256;t++) w.src0.q[256*i+t]=k==0?(HasMin?(1<<Bits)-1:0):pick(1<<Bits);
            }
            for (int j=0;j<stride;j++) {
                w.src1.d[j]=(pick(1001)-500)/43123.f;
                for (int s=0;s<16;s++) {
                    int sum=0;
                    for (int t=0;t<16;t++) {
                        int v=k==0 ? (j%2 ? -128 : 127) : pick(256)-128;
                        w.src1.q[256*j+16*s+t]=int8_t(v);
                        sum+=v;
                    }
                    w.src1.bsums[256*s+j]=sum;
                }
            }
            ref.src0=w.src0;
            ref.src1=w.src1;
#ifdef PM_AVX2_LAB
            if constexpr (HasMin) {
                lab.src0=w.src0;
                lab.src1=w.src1;
                pm_transposed<Bits>(lab,nr,stride,stride);
            }
#endif
            tiled_repack_src0<Sub>(&ref.src0,nr,1,Bias,Act);
            for (int j=0;j<nc;j+=16) {
                tiled_repack_src1(&ref.src1,j,1,Act);
                for (int i=0;i<nr;i+=16)
                    tiled_run_microtile<Sub,HasMin,Bias,Act>(ref.src0,ref.src1,i,j,1,0,ref.acc,256);
            }
#ifdef PM_AVX2_LAB
            if constexpr (HasMin) {
                for (int r=0;r<nr;r++)
                    if (std::memcmp(lab.acc+r*stride,ref.acc+r*256,sizeof(float)*stride)) std::abort();
            }
#endif
            pm_window<Bits,Sub,HasMin,Bias,Act>(w,nr,nc,stride);
            for (int r=0;r<nr;r++)
                if (std::memcmp(w.acc+r*stride,ref.acc+r*256,sizeof(float)*stride)) {
                    std::fprintf(stderr,"Mismatch at q%d test %d k%d row%d\n",Bits,test,k,r);
                    std::abort();
                }
        }
    }
    std::printf("TILETEST q%d 128 slabs exact vnni=%d\n",Bits,PM_TILE_VNNI);
}

int main() {
    test<2,16,true,0,false>();
    test<3,16,false,4,true>();
    test<4,32,true,0,false>();
    test<6,16,false,32,true>();
#ifdef PM_AVX2_LAB
    measure<2,16>();
    measure<4,32>();
#endif
}
