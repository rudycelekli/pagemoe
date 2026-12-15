// Synthetic, reproducible dot-product parity check. Never reads model weights.
static uint32_t pm_state = 42019;
static uint32_t pm_rand(void) {
    pm_state ^= pm_state << 13;
    pm_state ^= pm_state >> 17;
    pm_state ^= pm_state << 5;
    return pm_state;
}

static void pm_fill(void *p, size_t n) {
    for (size_t i=0;i<n;i++) ((unsigned char *)p)[i]=(unsigned char)pm_rand();
}

typedef void (*pm_ref)(int,float *,size_t,const void *,size_t,const void *,size_t,int);
static void pm_check(int bits, int bytes, pm_ref ref) {
    const int blocks=128;
    unsigned char *weights=malloc((size_t)bytes*blocks);
    block_q8_K *act=malloc(sizeof(*act)*(blocks+1)*4);
    if (!act || !weights) abort();
    for (int run=0;run<512;run++) {
        int count=1+pm_rand()%blocks;
        int pitch=count+(run%2);
        pm_fill(weights,bytes*count);
        for (int i=0;i<count;i++) {
            void *x=weights+i*bytes;
            uint16_t d=(uint16_t)(0x1800u+(pm_rand()%0x2400u));
            if (bits==2) {
                ((block_q2_K *)x)->d=d;
                ((block_q2_K *)x)->dmin=0x2b31;
            } else if (bits==4) {
                ((block_q4_K *)x)->d=d;
                ((block_q4_K *)x)->dmin=0x1753;
            } else if (bits==3) ((block_q3_K *)x)->d=d;
            else ((block_q6_K *)x)->d=d;
            for (int col=0;col<4;col++) {
                block_q8_K *q=&act[i+col*pitch];
                q->d=((int)(pm_rand()%100000)-50000)/1234567.f;
                pm_fill(q->qs,256);
                if (run<3) memset(q->qs,(int[]){0,127,128}[run],256);
                for (int j=0;j<16;j++) {
                    int s=0;
                    for (int k=0;k<16;k++) s+=q->qs[16*j+k];
                    q->bsums[j]=s;
                }
            }
        }
        float result[4],expected[4];
        pm_columns_dot(bits,4,count*256,weights,act,pitch*sizeof(*act),result);
        for (int col=0;col<4;col++)
            ref(count*256,expected+col,0,weights,0,act+col*pitch,0,1);
        if (memcmp(result,expected,sizeof(result))) {
            fprintf(stderr,"q%d mismatch at %d %a %a vs %a %a\n",bits,run,result[0],result[1],expected[0],expected[1]);
            exit(1);
        }
        int j=2*(run%2);
        pm_columns_dot(bits,2,count*256,weights,act+j*pitch,pitch*sizeof(*act),result+j);
        if (memcmp(result+j,expected+j,2*sizeof(float))) abort();
    }
    printf("STRIPETEST q%d 2048 exact outputs\n",bits);
    printf("PAIRTEST q%d 1024 exact outputs\n",bits);
    free(weights);
    free(act);
}

#include "stripe_check.h"

int main(void) {
#define CHECK(k) pm_check(k,sizeof(block_q##k##_K),ggml_vec_dot_q##k##_K_q8_K)
    CHECK(2); CHECK(3); CHECK(4); CHECK(6);
    if (setenv("PAGEMOE_STRIPE","1",1)) abort();
#define RANGE(k) pm_dispatch_check(k,sizeof(block_q##k##_K),ggml_vec_dot_q##k##_K_q8_K)
    RANGE(2); RANGE(3); RANGE(4); RANGE(6);
    return 0;
}
