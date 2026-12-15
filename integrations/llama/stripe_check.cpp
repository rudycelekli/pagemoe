// Differential test with upstream's real tile repacking and math.
#include "tiled-kernel.h"
#include "stripe_tile.h"
#include <cstdint>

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
    constexpr int groups=256/Sub;
    for (int test=0;test<32;test++) {
        const int nr=16*(1+test%3);
        const int nc=17+pick(240);
        const int stride=(nc+15)&~15;
        std::memset(w.acc,0,sizeof(w.acc));
        std::memset(ref.acc,0,sizeof(ref.acc));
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
                for (int t=0;t<256;t++) w.src0.q[256*i+t]=k==0?0:pick(1<<Bits);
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
            tiled_repack_src0<Sub>(&ref.src0,nr,1,Bias,Act);
            for (int j=0;j<nc;j+=16) {
                tiled_repack_src1(&ref.src1,j,1,Act);
                for (int i=0;i<nr;i+=16)
                    tiled_run_microtile<Sub,HasMin,Bias,Act>(ref.src0,ref.src1,i,j,1,0,ref.acc,256);
            }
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
}
