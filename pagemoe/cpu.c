// CPU MXFP4 kernels. Accept only contiguous, aligned little-endian buffers.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

static const float lut[16] = {0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6};

static int aligned4(Py_buffer v) {
    return ((uintptr_t)v.buf % 4 == 0) && (v.len % 4 == 0);
}

static void multiply(const float *x, const uint8_t *p, const uint8_t *s, float *y,
                     Py_ssize_t rows, Py_ssize_t width, const float *powers) {
    // Each exponent applies to 32 adjacent inputs in the original layout.
    for (Py_ssize_t i=0; i<rows; ++i) {
        float sum = 0;
        for (Py_ssize_t j=0; j<width; j+=32) {
            float a=0,b=0,c=0,d=0;
            for (int k=0; k<32; k+=4) {
                uint8_t u=*p++, v=*p++;
                a += x[j+k]   * lut[u&15];
                b += x[j+k+1] * lut[u>>4];
                c += x[j+k+2] * lut[v&15];
                d += x[j+k+3] * lut[v>>4];
            }
            sum += ((a+b)+(c+d))*powers[*s++];
        }
        y[i]=sum;
    }
}

#include "direct.h"

static void gather(const float *x, const uint8_t *p, const uint8_t *s, float *y,
                   Py_ssize_t count, Py_ssize_t width, const float *powers) {
    for (Py_ssize_t j=0; j<count; ++j) {
        for (Py_ssize_t i=0; i<width; i+=2) {
            uint8_t q=*p++;
            y[i]   += x[j] * (lut[q&15] * powers[*s++]);
            y[i+1] += x[j] * (lut[q>>4] * powers[*s++]);
        }
    }
}

// Active channels share a compact table of exponent rows. Iterate in channel order
// for each output, including when two independent requests touch the same group.
static PyObject *grouped(PyObject *self, PyObject *args) {
    Py_buffer x,p,s,ids;
    Py_ssize_t width;
    if (!PyArg_ParseTuple(args, "y*y*y*y*n", &x,&p,&s,&ids,&width)) return NULL;
    PyObject *out=NULL;
    Py_ssize_t n=ids.len/4;
    if (width<=0 || width%2 || !aligned4(ids) || !aligned4(x) || !n || !x.len ||
        n>PY_SSIZE_T_MAX/width || p.len!=n*width/2 || !s.len || s.len%width ||
        (x.len/4)%n || x.len/n>PY_SSIZE_T_MAX/width || memchr(s.buf,255,s.len)) {
        PyErr_SetString(PyExc_ValueError, "invalid grouped projection buffers");
        goto done;
    }
    const uint32_t *order=ids.buf;
    for (Py_ssize_t j=0; j<n; ++j) {
        if (order[j] >= (size_t)(s.len/width)) {
            PyErr_SetString(PyExc_ValueError, "invalid scale index");
            goto done;
        }
    }
    Py_ssize_t batch=x.len/4/n;
    out=PyBytes_FromStringAndSize(NULL,batch*width*4);
    if (!out) goto done;
    float *y=(float*)PyBytes_AS_STRING(out);
    memset(y,0,batch*width*4);
    float powers[256];
    for (int i=0; i<256; ++i) powers[i]=ldexpf(1.0f,i-127);
    const float *input=x.buf;
    const uint8_t *codes=p.buf, *scales=s.buf;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t j=0; j<n; ++j) {
        const uint8_t *scale=scales+order[j]*width;
        for (Py_ssize_t r=0; r<batch; ++r) {
            const float *value=input+r*n+j;
            if (*value != 0) gather(value,codes,scale,y+r*width,1,width,powers);
        }
        codes+=width/2;
    }
    Py_END_ALLOW_THREADS
done:
    PyBuffer_Release(&x); PyBuffer_Release(&p);
    PyBuffer_Release(&s); PyBuffer_Release(&ids);
    return out;
}

static PyObject *project(PyObject *self, PyObject *args) {
    Py_buffer x,p,s;
    Py_ssize_t width; int sparse;
    if (!PyArg_ParseTuple(args, "y*y*y*np", &x,&p,&s,&width,&sparse)) return NULL;
    PyObject *out=NULL;
    Py_ssize_t n=x.len/4;
    if (!aligned4(x) || !n || width<=0 || width%2 || n>PY_SSIZE_T_MAX/width ||
        width>PY_SSIZE_T_MAX/4 || (!sparse && n%32) || p.len!=n*width/2 ||
        s.len!=(sparse ? n*width : n*width/32)) {
        PyErr_SetString(PyExc_ValueError, "invalid MXFP4 buffers");
        goto done;
    }
    if (memchr(s.buf,255,s.len)) {
        PyErr_SetString(PyExc_ValueError, "invalid E8M0 scale");
        goto done;
    }
    out=PyBytes_FromStringAndSize(NULL,(Py_ssize_t)width*4);
    if (!out) goto done;
    float *y=(float*)PyBytes_AS_STRING(out);
    float powers[256];
    for (int i=0; i<256; ++i) powers[i]=ldexpf(1.0f,i-127);
    memset(y,0,width*sizeof(float));
    Py_BEGIN_ALLOW_THREADS
    if (sparse) gather(x.buf,p.buf,s.buf,y,n,width,powers);
    else multiply(x.buf,p.buf,s.buf,y,width,n,powers);
    Py_END_ALLOW_THREADS
done:
    PyBuffer_Release(&x);
    PyBuffer_Release(&p);
    PyBuffer_Release(&s);
    return out;
}
// MLX affine groups, 64 codes per scale and bias. Avoid an expanded copy.
static float half_value(const uint8_t *p) {
    uint16_t bits = p[0] | ((uint16_t)p[1] << 8);
#if defined(__FLT16_MANT_DIG__) && __FLT16_MANT_DIG__ == 11
    _Float16 h;
    memcpy(&h, &bits, sizeof(h));
    return (float)h;
#else
    unsigned e=(bits>>10)&31, m=bits&1023;
    if (!e) return (bits&32768 ? -1.0f : 1.0f)*m*0x1p-24f;
    uint32_t u=((uint32_t)(bits&32768)<<16) | ((e==31 ? 255 : e+112)<<23) | (m<<13);
    float v;
    memcpy(&v, &u, sizeof(v));
    return v;
#endif
}

static float bf16(const uint8_t *p) {
    uint32_t u = ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 24);
    float v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

typedef struct {
    const float *input;
    const uint8_t *packed, *scales, *biases;
    float *output;
    size_t n, rows, parts;
    int bits, fp16, batch;
} AffineTask;

// Independent output rows. Every partition retains the same FP32 sum order.
static void affine_rows(void *context, size_t index) {
    AffineTask *task=context;
    const size_t n=task->n, block=task->rows/task->parts;
    const size_t lo=index*block, hi=index+1==task->parts?task->rows:lo+block;
    const uint8_t *q=task->packed+lo*(task->bits==8?n:n/2), *sc=task->scales+lo*(n/32), *bs=task->biases+lo*(n/32);
    const float *input=task->input;
    float *y=task->output;
    for (size_t i=lo;i<hi;i++) {
        float sum=0;
        for (size_t j=0;j<n;j+=64) {
            float scale=task->fp16?half_value(sc):bf16(sc);
            float bias=task->fp16?half_value(bs):bf16(bs);
            sc+=2; bs+=2;
            float a=0,b0=0,c=0,d=0;
            if (task->bits==8) {
                for (int k=0;k<64;k+=4) {
                    a += input[j+k]*(bias+scale*(*q++));
                    b0+= input[j+k+1]*(bias+scale*(*q++));
                    c += input[j+k+2]*(bias+scale*(*q++));
                    d += input[j+k+3]*(bias+scale*(*q++));
                }
            } else for (int k=0;k<64;k+=4) {
                uint8_t u=*q++,v=*q++;
                a += input[j+k]*(bias+scale*(u&15));
                b0+= input[j+k+1]*(bias+scale*(u>>4));
                c += input[j+k+2]*(bias+scale*(v&15));
                d += input[j+k+3]*(bias+scale*(v>>4));
            }
            sum+=(a+b0)+(c+d);
        }
        y[i]=sum;
    }
}

#include "tile.h"

static PyObject *affine(PyObject *self, PyObject *args) {
    Py_buffer x, p, s, b;
    int parallel=0, bits=4, fp16=0, tile=0;
    if (!PyArg_ParseTuple(args, "y*y*y*y*|pipi", &x,&p,&s,&b,&parallel,&bits,&fp16,&tile)) return NULL;
    PyObject *out=NULL;
    if (tile < 0 || tile > 64 || (tile && (x.len/4)%tile)) {
        PyErr_SetString(PyExc_ValueError, "invalid affine tile size");
        goto done;
    }
    int batch=tile ? tile : 1;
    Py_ssize_t n=x.len/4/batch;
    Py_ssize_t stride = bits==8 ? n : n/2;
    if ((bits!=4 && bits!=8) || !aligned4(x) || !n || n%64 || !p.len || p.len%stride ||
        s.len!=p.len/(bits==8?32:16) || s.len!=b.len) {
        PyErr_SetString(PyExc_ValueError, "invalid affine buffers");
        goto done;
    }
    Py_ssize_t rows=p.len/stride;
    if (rows > PY_SSIZE_T_MAX/(4*batch)) {
        PyErr_SetString(PyExc_ValueError, "too many output elements");
        goto done;
    }
    out=PyBytes_FromStringAndSize(NULL,rows*4*batch);
    if (!out) goto done;
    AffineTask task={x.buf,p.buf,s.buf,b.buf,(float*)PyBytes_AS_STRING(out),n,rows,1,bits,fp16,batch};
    void (*compute)(void *,size_t) = tile ? tiled_rows : affine_rows;
    Py_BEGIN_ALLOW_THREADS
#ifdef __APPLE__
    if (parallel && rows >= 512) {
        task.parts=16;
        dispatch_apply_f(task.parts,dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT,0),
                         &task,compute);
    } else
#elif defined(__linux__) && defined(_OPENMP)
    if (parallel && rows >= 512) {
        int threads=omp_get_max_threads();
        if (threads>8) threads=8;
        task.parts=threads;
#pragma omp parallel for num_threads(threads)
        for (int i=0; i<threads; ++i) compute(&task,i);
    } else
#endif
    {
        compute(&task,0);
    }
    Py_END_ALLOW_THREADS
done:
    PyBuffer_Release(&x); PyBuffer_Release(&p); PyBuffer_Release(&s); PyBuffer_Release(&b);
    return out;
}
#include "union.h"
#include "reader.h"
#include "ans.h"
#include "bf16.h"
static PyMethodDef methods[]={
    {"pack_bf16",pack_bf16,METH_VARARGS,"Pack an exact BF16 cache block."},
    {"expand_bf16",expand_bf16,METH_VARARGS,"Expand a BF16 cache block into FP32."},
    {"direct",direct,METH_VARARGS,"MXFP4 projection from original rows."},
    {"ordered_down",ordered_down,METH_VARARGS,"Project original rows in mapped reduction order."},
    {"transpose_live",transpose_live,METH_VARARGS,"Transpose requested MXFP4 rows only."},
    {"transpose_pages",transpose_pages,METH_VARARGS,"Transpose MXFP4 pairs without unpacking."},
    {"union_down",union_down,METH_VARARGS,"Live channel union on mapped pages."},
    {"grouped",grouped,METH_VARARGS,"Gather from compact scale rows."},
    {"codec",codec,METH_VARARGS,"Encode or decode a scale row."},
#ifndef _WIN32
    {"read_affine", read_affine, METH_VARARGS, "Read and project disjoint packed row ranges."},
#endif
    {"affine",affine,METH_VARARGS,"Packed affine matrix-vector product."},
    {"project",project,METH_VARARGS,"Packed matrix-vector product."},
    {NULL}
};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,"_cpu",NULL,-1,methods};
PyMODINIT_FUNC PyInit__cpu(void) {
    PyObject *m = PyModule_Create(&module);
    if (m && PyModule_AddIntConstant(m, "MAX_READERS", MAX_READERS) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
