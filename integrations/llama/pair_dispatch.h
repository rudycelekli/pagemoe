// After ggml has converted activations to the dot-product layout. Restrict
// dispatch to dense, non-broadcast matrices. Never cross a worker boundary.
#if defined(__AVX2__) && defined(__FMA__)
    if (ne11 >= 2 && ne12 == 1 && ne13 == 1 && ne02 == 1 && ne03 == 1 &&
        ir1_end-ir1_start >= 2 && num_rows_per_vec_dot == 1 &&
        vec_dot_type == GGML_TYPE_Q8_K && ne00 % 256 == 0 &&
        nb0 == sizeof(float) && !params->use_ref) {
        const int pm_bits = type == GGML_TYPE_Q2_K ? 2 : type == GGML_TYPE_Q3_K ? 3 :
                            type == GGML_TYPE_Q4_K ? 4 : type == GGML_TYPE_Q6_K ? 6 : 0;
        static _Thread_local int pm_pair = -1, pm_stripe, pm_seen;
        if (pm_pair < 0) {
            const char *env = getenv("PAGEMOE_PAIR");
            const char *prompt = getenv("PAGEMOE_STRIPE");
            pm_pair = env && !strcmp(env, "1");
            pm_stripe = prompt && !strcmp(prompt, "1");
        }
        const int pm_prompt = ne11 >= 4;
        if (pm_bits && ((pm_prompt && pm_stripe) || (ne11 == 2 && pm_pair))) {
            extern void pm_columns_dot(int bits, int width, int n, const void *x,
                                       const void *y, size_t stride, float *out);
            const int pm_key = 1 << (pm_bits + 8*pm_prompt);
            if (!(pm_seen & pm_key) && (!pm_prompt || ir1_end-ir1_start >= 4)) {
                pm_seen |= pm_key;
                if (pm_prompt) fprintf(stderr,"\nPMSTRIPE %d\n",pm_bits);
                else fprintf(stderr,"\nPMPAIR %d\n",pm_bits);
            }
            for (int64_t col=ir1_start; col<ir1_end; ) {
                const int width = col+4<=ir1_end ? 4 : col+2<=ir1_end ? 2 : 1;
                const char *act = (const char *)wdata + col*src1_col_stride;
                for (int64_t row=ir0_start; row<ir0_end; ++row) {
                    const char *weights = (const char *)src0->data + row*nb01;
                    float out[4];
                    if (width==1) vec_dot(ne00,out,0,weights,0,act,0,1);
                    else pm_columns_dot(pm_bits,width,ne00,weights,act,src1_col_stride,out);
                    for (int j=0; j<width; ++j)
                        ((float *)((char *)dst->data + (col+j)*nb1))[row] = out[j];
                }
                col += width;
            }
            return;
        }
    }
#endif
