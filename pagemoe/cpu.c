// Single-token MXFP4 kernels. Accept only contiguous, aligned little-endian buffers.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <math.h>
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
// MLX groupwise affine uint4, 64 weights per BF16 scale and bias.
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
} AffineTask;

// Independent output rows. Every partition retains the same FP32 sum order.
static void affine_rows(void *context, size_t index) {
    AffineTask *task=context;
    const size_t n=task->n, block=task->rows/task->parts;
    const size_t lo=index*block, hi=index+1==task->parts?task->rows:lo+block;
    const uint8_t *q=task->packed+lo*(n/2), *sc=task->scales+lo*(n/32), *bs=task->biases+lo*(n/32);
    const float *input=task->input;
    float *y=task->output;
    for (size_t i=lo;i<hi;i++) {
        float sum=0;
        for (size_t j=0;j<n;j+=64) {
            float scale=bf16(sc), bias=bf16(bs);
            sc+=2; bs+=2;
            float a=0,b0=0,c=0,d=0;
            for (int k=0;k<64;k+=4) {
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

static PyObject *affine(PyObject *self, PyObject *args) {
    Py_buffer x, p, s, b;
    int parallel=0;
    if (!PyArg_ParseTuple(args, "y*y*y*y*|p", &x,&p,&s,&b,&parallel)) return NULL;
    PyObject *out=NULL;
    Py_ssize_t n=x.len/4;
    if (!aligned4(x) || !n || n%64 || p.len%(n/2) || s.len!=p.len/16 || s.len!=b.len) {
        PyErr_SetString(PyExc_ValueError, "invalid affine buffers");
        goto done;
    }
    Py_ssize_t rows=p.len/(n/2);
    out=PyBytes_FromStringAndSize(NULL,rows*4);
    if (!out) goto done;
    AffineTask task={x.buf,p.buf,s.buf,b.buf,(float*)PyBytes_AS_STRING(out),n,rows,1};
    Py_BEGIN_ALLOW_THREADS
#ifdef __APPLE__
    if (parallel && rows >= 512) {
        task.parts=16;
        dispatch_apply_f(task.parts,dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT,0),
                         &task,affine_rows);
    } else
#endif
    {
        affine_rows(&task,0);
    }
    Py_END_ALLOW_THREADS
done:
    PyBuffer_Release(&x); PyBuffer_Release(&p); PyBuffer_Release(&s); PyBuffer_Release(&b);
    return out;
}
#include "ans.h"
static PyMethodDef methods[]={{"codec",codec,METH_VARARGS,"Encode or decode a scale row."},{"affine",affine,METH_VARARGS,"Packed Qwen3 matrix-vector product."},{"project",project,METH_VARARGS,"Packed matrix-vector product."},{NULL}};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,"_cpu",NULL,-1,methods};
PyMODINIT_FUNC PyInit__cpu(void) {return PyModule_Create(&module);}
