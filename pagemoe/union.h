// Fused reader for the transposed PageMoE down matrix. Walk a 32-channel
// scale group only when some caller needs it. No intermediate gather buffers.
static PyObject *union_down(PyObject *self, PyObject *args) {
    Py_buffer x, data;
    Py_ssize_t width, channels;
    int table;
    if (!PyArg_ParseTuple(args, "y*y*nnp", &x, &data, &width, &channels, &table)) return NULL;
    PyObject *result = NULL;
    if (!aligned4(x) || !x.len || channels <= 0 || channels % 32 ||
        width <= 0 || width % 2 || x.len/4 % channels ||
        channels > PY_SSIZE_T_MAX/width ||
        data.len != (channels/32)*width*17) {
        PyErr_SetString(PyExc_ValueError, "invalid mapped projection");
        goto done;
    }
    const Py_ssize_t batch = x.len/4/channels;
    if (batch > PY_SSIZE_T_MAX/4/width) {
        PyErr_SetString(PyExc_ValueError, "output too large");
        goto done;
    }
    const float *inputs = x.buf;
    const uint8_t *codes = data.buf, *scales = codes + channels*width/2;
    float powers[256], decoded[256][16];
    for (int i=0; i<255; i++) {
        powers[i] = ldexpf(1.f,i-127);
        if (table) for (int j=0; j<16; j++) decoded[i][j] = powers[i]*lut[j];
    }
    PyObject *out = PyBytes_FromStringAndSize(NULL, batch*width*4);
    if (!out) goto done;
    float *y = (float*)PyBytes_AS_STRING(out);
    memset(y, 0, batch*width*4);
    Py_ssize_t live=0, groups=0;
    int invalid=0;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t g=0; g<channels/32 && !invalid; ++g) {
        uint32_t mask=0;
        for (Py_ssize_t r=0; r<batch; ++r) {
            const float *v=inputs+r*channels+32*g;
            for (int i=0; i<32; i++) {
                if (!isfinite(v[i])) invalid=1;
                if (v[i]!=0) mask|=UINT32_C(1)<<i;
            }
        }
        if (!mask || invalid) continue;
        const uint8_t *s=scales+g*width;
        if (memchr(s,255,width)) { invalid=1; break; }
        groups++;
        for (int i=0; i<32; i++) if (mask & (UINT32_C(1)<<i)) {
            const Py_ssize_t j=32*g+i;
            const uint8_t *p=codes+j*(width/2);
            live++;
            for (Py_ssize_t r=0; r<batch; ++r) {
                const float *a=inputs+r*channels+j;
                if (*a==0) continue;
                float *dst=y+r*width;
                if (!table) gather(a,p,s,dst,1,width,powers);
                else for (Py_ssize_t k=0; k<width; k+=2) {
                    const uint8_t q=p[k/2];
                    dst[k]   += *a * decoded[s[k]][q&15];
                    dst[k+1] += *a * decoded[s[k+1]][q>>4];
                }
            }
        }
    }
    Py_END_ALLOW_THREADS
    if (invalid) {
        Py_DECREF(out);
        PyErr_SetString(PyExc_ValueError, "invalid activation or active scale");
    } else result = Py_BuildValue("Nnn", out, live, groups);
done:
    PyBuffer_Release(&x);
    PyBuffer_Release(&data);
    return result;
}
