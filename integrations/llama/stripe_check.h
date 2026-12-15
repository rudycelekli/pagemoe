// Exercise the actual inserted dispatch with worker offsets and padded strides.
// Sentinels catch writes to unassigned rows, columns and output padding.
enum { GGML_TYPE_Q2_K=2, GGML_TYPE_Q3_K=3, GGML_TYPE_Q4_K=4,
       GGML_TYPE_Q6_K=6, GGML_TYPE_Q8_K=8 };
static void pm_chunk(int type, pm_ref vec_dot, int bytes, void *weights, void *wdata,
                     void *out, int columns, int begin, int end, int *ran) {
    struct tensor { void *data; } src={weights}, result={out};
    struct tensor *src0=&src, *dst=&result;
    struct options { int use_ref; } value={0}, *params=&value;
    const int ne11=columns, ne12=1, ne13=1, ne02=1, ne03=1, num_rows_per_vec_dot=1;
    const int vec_dot_type=GGML_TYPE_Q8_K, ne00=512;
    const int ir1_start=begin, ir1_end=end, ir0_start=1, ir0_end=4;
    const size_t src1_col_stride=3*sizeof(block_q8_K);
    const size_t nb0=sizeof(float), nb1=7*nb0, nb01=3*bytes;
    *ran=1;
#include "pair_dispatch.h"
    *ran=0;
}

static void pm_dispatch_check(int bits, int bytes, pm_ref ref) {
    const int cols=35;
    unsigned char *weights=malloc(5*3*bytes);
    block_q8_K *act=malloc(cols*3*sizeof(*act));
    if (!weights || !act) abort();
    pm_fill(weights,5*3*bytes);
    for (int i=0;i<15;i++) {
        void *x=weights+i*bytes;
        if (bits==2) {
            ((block_q2_K *)x)->d=0x2011;
            ((block_q2_K *)x)->dmin=0x2031;
        } else if (bits==4) {
            ((block_q4_K *)x)->d=0x2122;
            ((block_q4_K *)x)->dmin=0x2021;
        } else if (bits==3) ((block_q3_K *)x)->d=0x2421;
        else ((block_q6_K *)x)->d=0x2107;
    }
    for (int i=0;i<cols*3;i++) {
        act[i].d=(i+1)/12001.f;
        pm_fill(act[i].qs,256);
        for (int j=0;j<16;j++) {
            int v=0;
            for (int k=0;k<16;k++) v+=act[i].qs[16*j+k];
            act[i].bsums[j]=v;
        }
    }
    for (int begin=0;begin<cols;begin++) {
        for (int end=begin+1;end<=cols;end++) {
            float expected[35*7],output[35*7];
            memset(expected,0xa5,sizeof(expected));
            memset(output,0xa5,sizeof(output));
            int ran;
            pm_chunk(bits,ref,bytes,weights,act,output,cols,begin,end,&ran);
            if (ran!=(end-begin>=2)) abort();
            if (ran)
                for (int c=begin;c<end;c++)
                    for (int r=1;r<4;r++)
                        ref(512,expected+7*c+r,0,weights+r*3*bytes,0,act+c*3,0,1);
            if (memcmp(output,expected,sizeof(output))) abort();
        }
    }
    free(act);
    free(weights);
    printf("STRIDE q%d 630 worker ranges exact\n",bits);
}
