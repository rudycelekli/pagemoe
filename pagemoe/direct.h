#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>

// Every E2M1 value is exactly representable by a half with a zero low byte.
// Expand sixteen nibbles using the high-byte lookup, preserving signed zero.
static inline float32x4_t accumulate16(float32x4_t acc, const float *x, uint8x16_t codes) {
    const uint8x16_t high = {
        0x00,0x38,0x3c,0x3e,0x40,0x42,0x44,0x46,
        0x80,0xb8,0xbc,0xbe,0xc0,0xc2,0xc4,0xc6
    };
    uint8x16_t v = vqtbl1q_u8(high, codes);
    float16x8_t a = vreinterpretq_f16_u8(vzip1q_u8(vdupq_n_u8(0),v));
    float16x8_t b = vreinterpretq_f16_u8(vzip2q_u8(vdupq_n_u8(0),v));
    acc = vfmaq_f32(acc, vld1q_f32(x), vcvt_f32_f16(vget_low_f16(a)));
    acc = vfmaq_f32(acc, vld1q_f32(x+4), vcvt_f32_f16(vget_high_f16(a)));
    acc = vfmaq_f32(acc, vld1q_f32(x+8), vcvt_f32_f16(vget_low_f16(b)));
    return vfmaq_f32(acc, vld1q_f32(x+12), vcvt_f32_f16(vget_high_f16(b)));
}

static void direct_dense(const float *x, const uint8_t *p, const uint8_t *s,
                         float *output, size_t rows, size_t n, const float *powers) {
    for (size_t row=0; row<rows; row++) {
        float sum = 0;
        for (size_t j=0; j<n; j+=32) {
            uint8x16_t bytes = vld1q_u8(p);
            p += 16;
            uint8x16_t lo = vandq_u8(bytes, vdupq_n_u8(15));
            uint8x16_t hi = vshrq_n_u8(bytes, 4);
            float32x4_t acc = accumulate16(vdupq_n_f32(0), x+j, vzip1q_u8(lo,hi));
            acc = accumulate16(acc, x+j+16, vzip2q_u8(lo,hi));
            float32x2_t pair = vpadd_f32(vget_low_f32(acc),vget_high_f32(acc));
            sum += (vget_lane_f32(pair,0) + vget_lane_f32(pair,1)) * powers[*s++];
        }
        output[row] = sum;
    }
}
#else
#define direct_dense multiply
#endif

// Original MXFP4 layout. Plan nonzero inputs once, then reuse that plan for
// every output row. Each packet ends at an original 32-value scale boundary.
typedef struct {
    size_t column;
    float value;
    int last;
} ActiveInput;

typedef struct {
    const float *x, *powers;
    const uint8_t *codes, *scales;
    const ActiveInput *plan;
    float *output;
    size_t n, rows, count, parts;
} DirectTask;

static void direct_rows(void *ctx, size_t index) {
    DirectTask *task = ctx;
    size_t block = task->rows / task->parts;
    size_t lo = index * block;
    size_t hi = index + 1 == task->parts ? task->rows : lo + block;
    size_t n = task->n;
    const uint8_t *p = task->codes + lo * (n / 2);
    const uint8_t *s = task->scales + lo * (n / 32);
    if (!task->plan) {
        direct_dense(task->x, p, s, task->output + lo, hi-lo, n, task->powers);
        return;
    }
    for (size_t row = lo; row < hi; row++, p += n / 2, s += n / 32) {
        float sum = 0;
        for (size_t i = 0; i < task->count; ) {
            float acc[4] = {0};
            const ActiveInput *a;
            do {
                a = task->plan + i++;
                const size_t col = a->column;
                const int q = (p[col/2] >> ((col & 1)*4)) & 15;
                acc[col & 3] += a->value * lut[q];
            } while (!a->last);
            // Same four lanes, pairwise reduction and group order as multiply().
            sum += ((acc[0]+acc[1])+(acc[2]+acc[3])) * task->powers[s[a->column/32]];
        }
        task->output[row] = sum;
    }
}

static PyObject *direct(PyObject *self, PyObject *args) {
    Py_buffer x, p, s;
    int skip = 1, parallel = 1;
    if (!PyArg_ParseTuple(args,"y*y*y*|pp",&x,&p,&s,&skip,&parallel)) return NULL;
    PyObject *out = NULL;
    ActiveInput *plan = NULL;
    Py_ssize_t n = x.len/4;
    if (!aligned4(x) || !n || n%32 || !p.len || p.len%(n/2) ||
        s.len != p.len/16 || memchr(s.buf,255,s.len)) {
        PyErr_SetString(PyExc_ValueError,"invalid direct MXFP4 buffers");
        goto done;
    }
    const float *values = x.buf;
    Py_ssize_t count = 0;
    for (Py_ssize_t i=0; i<n; i++) {
        if (!isfinite(values[i])) {
            PyErr_SetString(PyExc_ValueError,"nonfinite input");
            goto done;
        }
        count += values[i] != 0;
    }
    // Above 1/8 density use the dense loop to avoid indirect loads.
    if (skip && count && count <= n/8) {
        plan = PyMem_Calloc((size_t)count, sizeof(*plan));
        if (!plan) {
            PyErr_NoMemory();
            goto done;
        }
        Py_ssize_t j=0;
        for (Py_ssize_t i=0; i<n; i++) {
            if (values[i] == 0) continue;
            if (j >= count) {
                PyErr_SetString(PyExc_ValueError,"input changed during planning");
                goto done;
            }
            if (j) plan[j-1].last = plan[j-1].column/32 != (size_t)i/32;
            plan[j++] = (ActiveInput){(size_t)i,values[i],1};
        }
        if (j != count) {
            PyErr_SetString(PyExc_ValueError,"input changed during planning");
            goto done;
        }
    }
    Py_ssize_t rows = p.len/(n/2);
    out = PyBytes_FromStringAndSize(NULL,rows*4);
    if (!out) goto done;
    if (!count) {
        memset(PyBytes_AS_STRING(out),0,rows*4);
        goto done;
    }
    float powers[256];
    for (int i=0; i<256; i++) powers[i] = ldexpf(1.0f,i-127);
    DirectTask task = {values,powers,p.buf,s.buf,plan,(float*)PyBytes_AS_STRING(out),
                       (size_t)n,(size_t)rows,(size_t)count,1};
    Py_BEGIN_ALLOW_THREADS
#ifdef __APPLE__
    if (parallel && rows >= 512) {
        task.parts = 16;
        dispatch_apply_f(task.parts,dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT,0),
                         &task,direct_rows);
    } else
#endif
    {
        direct_rows(&task,0);
    }
    Py_END_ALLOW_THREADS
done:
    PyMem_Free(plan);
    PyBuffer_Release(&x);
    PyBuffer_Release(&p);
    PyBuffer_Release(&s);
    return out;
}
