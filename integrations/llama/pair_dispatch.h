// This file is inserted in ggml_compute_forward_mul_mat_one_chunk, after
// conversion to the dot activation type and before the stock blocking loop.
#if defined(__AVX2__) && defined(__FMA__)
    if (ne11 == 2 && ne12 == 1 && ne13 == 1 && ne02 == 1 && ne03 == 1 &&
        ir1_start == 0 && ir1_end == 2 && num_rows_per_vec_dot == 1 &&
        vec_dot_type == GGML_TYPE_Q8_K && ne00 % 256 == 0 &&
        nb0 == sizeof(float) && !params->use_ref) {
        const int pm_bits = type == GGML_TYPE_Q2_K ? 2 : type == GGML_TYPE_Q3_K ? 3 :
                            type == GGML_TYPE_Q4_K ? 4 : type == GGML_TYPE_Q6_K ? 6 : 0;
        static _Thread_local int pm_enabled = -1;
        static _Thread_local int pm_seen;
        if (pm_enabled < 0) {
            const char *env = getenv("PAGEMOE_PAIR");
            pm_enabled = env && !strcmp(env, "1");
        }
        if (pm_enabled && pm_bits) {
            extern void pm_pair_dot(int bits, int n, const void *x, const void *y,
                                    size_t stride, float *a, float *b);
            if (!(pm_seen & (1<<pm_bits))) {
                pm_seen |= 1<<pm_bits;
                fprintf(stderr,"\nPMPAIR %d\n",pm_bits);
            }
            float *pm_out = (float *)dst->data;
            float *pm_next = (float *)((char *)dst->data+nb1);
            for (int64_t pm_row = ir0_start; pm_row < ir0_end; ++pm_row) {
                pm_pair_dot(pm_bits, ne00, (const char *)src0->data + pm_row*nb01,
                            wdata, src1_col_stride, pm_out+pm_row, pm_next+pm_row);
            }
            return;
        }
    }
#endif
