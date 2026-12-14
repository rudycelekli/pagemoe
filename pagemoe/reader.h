/* Positional reads keep the file cursor intact. Each task owns matching
   ranges of the packed matrix, scales, biases and output rows. */
#if defined(__APPLE__) || (defined(__linux__) && defined(_OPENMP))
#define MAX_READERS 16
#elif defined(_WIN32)
#define MAX_READERS 0
#else
#define MAX_READERS 1
#endif

#ifndef _WIN32
#include <unistd.h>
#include <errno.h>

typedef struct {
    AffineTask math;
    int fd;
    int64_t offset[3];
    uint8_t *dest[3];
    size_t stride[3];
    int error[16];
    int tiled;
} ReadTask;

static void read_rows(void *context, size_t index) {
    ReadTask *t = context;
    AffineTask *a = &t->math;
    size_t block = a->rows/a->parts;
    size_t lo = index*block;
    size_t count = index+1 == a->parts ? a->rows-lo : block;
    for (int k=0; k<3; ++k) {
        size_t start = lo*t->stride[k], length = count*t->stride[k];
        ssize_t n = pread(t->fd, t->dest[k]+start, length, (off_t)(t->offset[k]+start));
        if (n < 0 || (size_t)n != length) {
            t->error[index] = n < 0 ? errno : EIO;
            return;
        }
    }
    if (t->tiled) tiled_rows(a, index);
    else affine_rows(a, index);
}

static PyObject *read_affine(PyObject *self, PyObject *args) {
    Py_buffer x, scratch;
    int fd, bits, fp16, tile, parts;
    long long offsets[3];
    Py_ssize_t rows;
    if (!PyArg_ParseTuple(args, "y*w*inLLLipii", &x, &scratch, &fd, &rows,
            offsets, offsets+1, offsets+2, &bits, &fp16, &tile, &parts)) return NULL;
    PyObject *out = NULL;
    int batch = tile ? tile : 1;
    if (fd < 0 || rows < 1 || tile < 0 || tile > 64 || parts < 1 || parts > MAX_READERS ||
        (bits != 4 && bits != 8) || !aligned4(x) || !x.len || x.len%(batch*64*4)) {
        PyErr_SetString(PyExc_ValueError, "invalid row reader parameters");
        goto done;
    }
    size_t width = x.len/(batch*4);
    size_t packed = bits == 8 ? width : width/2, scales = width/32;
    size_t stride = packed + 2*scales;
    uintptr_t src=(uintptr_t)x.buf, dst=(uintptr_t)scratch.buf;
    if ((size_t)rows > (size_t)scratch.len/stride || rows > PY_SSIZE_T_MAX/(4*batch) ||
        (src >= dst ? src-dst < (size_t)scratch.len : dst-src < (size_t)x.len)) {
        PyErr_SetString(PyExc_ValueError, "insufficient or overlapping row buffer");
        goto done;
    }
    uint8_t *p = scratch.buf, *s = p+packed*rows, *b = s+scales*rows;
    ReadTask task = {.fd=fd, .tiled=tile, .dest={p,s,b}, .stride={packed,scales,scales}};
    for (int k=0; k<3; ++k) {
        if (offsets[k]<0 || (uint64_t)offsets[k] > INT64_MAX-task.stride[k]*rows) {
            PyErr_SetString(PyExc_ValueError, "invalid row file offset");
            goto done;
        }
        task.offset[k] = offsets[k];
    }
    if (rows < parts) parts=(int)rows;
    out = PyBytes_FromStringAndSize(NULL,rows*batch*4);
    if (!out) goto done;
    task.math = (AffineTask){x.buf,p,s,b,(float*)PyBytes_AS_STRING(out),width,rows,parts,bits,fp16,batch};
    Py_BEGIN_ALLOW_THREADS
#ifdef __APPLE__
    if (parts > 1)
        dispatch_apply_f(parts,dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT,0),
                         &task,read_rows);
    else read_rows(&task, 0);
#else
#ifdef _OPENMP
#pragma omp parallel for num_threads(parts) if(parts > 1)
#endif
    for (int i=0; i<parts; ++i) read_rows(&task, i);
#endif
    Py_END_ALLOW_THREADS
    for (int i=0; i<parts; ++i) {
        if (task.error[i]) {
            Py_CLEAR(out);
            errno = task.error[i];
            PyErr_SetFromErrno(PyExc_OSError);
            break;
        }
    }
done:
    PyBuffer_Release(&x);
    PyBuffer_Release(&scratch);
    return out;
}
#endif
