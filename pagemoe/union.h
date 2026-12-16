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

// Transpose in 32-channel by 128-output tiles. Each destination segment
// is one cache line at full size. Never expand the matrix to one byte/code.
static PyObject *transpose_pages(PyObject *self, PyObject *args) {
    Py_buffer p, s;
    Py_ssize_t width;
    if (!PyArg_ParseTuple(args,"y*y*n",&p,&s,&width)) return NULL;
    PyObject *out=NULL;
    if (width<=0 || width%2 || !p.len || p.len%width || (p.len/width)%16 ||
        s.len!=p.len/16 || p.len>PY_SSIZE_T_MAX-s.len || memchr(s.buf,255,s.len)) {
        PyErr_SetString(PyExc_ValueError,"invalid MXFP4 transpose");
        goto done;
    }
    out=PyBytes_FromStringAndSize(NULL,p.len+s.len);
    if (!out) goto done;
    const Py_ssize_t half=p.len/width, stride=width/2;
    const uint8_t *src=p.buf, *scale=s.buf;
    uint8_t *dst=(uint8_t*)PyBytes_AS_STRING(out);
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t j=0; j<half; j+=16) {
        for (Py_ssize_t base=0; base<stride; base+=64) {
            uint8_t tile[32][64];
            const int n=stride-base<64?(int)(stride-base):64;
            for (int k=0; k<n; ++k) {
                const uint8_t *a=src+2*(base+k)*half+j;
                const uint8_t *b=a+half;
                for (int i=0; i<16; ++i) {
                    tile[2*i][k]=(a[i]&15)|(b[i]<<4);
                    tile[2*i+1][k]=(a[i]>>4)|(b[i]&240);
                }
            }
            for (int i=0; i<32; ++i)
                memcpy(dst+(2*j+i)*stride+base,tile[i],n);
        }
        for (Py_ssize_t r=0; r<width; ++r)
            dst[p.len+(j/16)*width+r]=scale[r*(half/16)+j/16];
    }
    Py_END_ALLOW_THREADS
done:
    PyBuffer_Release(&p);
    PyBuffer_Release(&s);
    return out;
}

// Build only requested code and scale rows from the unmodified checkpoint.
// The sorted lists are copied before releasing the GIL.
static PyObject *transpose_live(PyObject *self, PyObject *args) {
    Py_buffer p,s,ids,groups;
    Py_ssize_t width;
    if (!PyArg_ParseTuple(args,"y*y*y*y*n",&p,&s,&ids,&groups,&width)) return NULL;
    PyObject *out=NULL;
    uint32_t *index=NULL;
    const Py_ssize_t n=ids.len/4, m=groups.len/4;
    if (width<=0 || width%2 || !p.len || p.len%width || (p.len/width)%16 ||
        s.len!=p.len/16 || p.len>PY_SSIZE_T_MAX-s.len || !n || !m ||
        ids.len%4 || groups.len%4 || ids.len>PY_SSIZE_T_MAX-groups.len ||
        n>p.len/width*2 || m>s.len/width) {
        PyErr_SetString(PyExc_ValueError,"invalid selective transpose");
        goto done;
    }
    index=PyMem_Malloc(ids.len+groups.len);
    if (!index) { PyErr_NoMemory(); goto done; }
    memcpy(index,ids.buf,ids.len);
    memcpy(index+n,groups.buf,groups.len);
    const Py_ssize_t half=p.len/width, stride=width/2;
    for (Py_ssize_t i=0;i<n+m;i++) {
        if (index[i]>=(size_t)(i<n?half*2:half/16) ||
            (i && i!=n && index[i]<=index[i-1])) {
            PyErr_SetString(PyExc_ValueError,"invalid row index");
            goto done;
        }
    }
    out=PyBytes_FromStringAndSize(NULL,n*stride+m*width);
    if (!out) goto done;
    const uint8_t *src=p.buf, *scale=s.buf;
    uint8_t *dst=(uint8_t*)PyBytes_AS_STRING(out);
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t base=0;base<stride;base+=64) {
        const int count=stride-base<64?(int)(stride-base):64;
        for (Py_ssize_t j=0;j<n;j++) {
            const uint32_t col=index[j];
            const uint8_t *a=src+2*base*half+(col>>1);
            const int shift=(col&1)*4;
            uint8_t *row=dst+j*stride+base;
            for (int k=0;k<count;k++) {
                const Py_ssize_t pos=2*k*half;
                row[k]=((a[pos]>>shift)&15)|((a[pos+half]>>shift)<<4);
            }
        }
    }
    for (Py_ssize_t j=0;j<m;j++)
        for (Py_ssize_t r=0;r<width;r++)
            dst[n*stride+j*width+r]=scale[r*(half/16)+index[n+j]];
    Py_END_ALLOW_THREADS
done:
    PyMem_Free(index);
    PyBuffer_Release(&p); PyBuffer_Release(&s);
    PyBuffer_Release(&ids); PyBuffer_Release(&groups);
    return out;
}

// A miss reads the original rows in place, with the mapped kernel's
// per-channel scaling and addition order. No transpose or sum reassociation.
static PyObject *ordered_down(PyObject *self, PyObject *args) {
    Py_buffer v,p,s;
    Py_ssize_t channels;
    if (!PyArg_ParseTuple(args,"y*y*y*n",&v,&p,&s,&channels)) return NULL;
    PyObject *out=NULL;
    Py_ssize_t *active=NULL;
    if (!aligned4(v) || !v.len || channels<=0 || channels%32 ||
        v.len/4%channels || !p.len || p.len%(channels/2) || p.len/16!=s.len ||
        channels>PY_SSIZE_T_MAX/(Py_ssize_t)sizeof(*active)) {
        PyErr_SetString(PyExc_ValueError,"invalid ordered MXFP4 input");
        goto done;
    }
    const Py_ssize_t width=p.len/(channels/2), batch=v.len/4/channels;
    if (width>PY_SSIZE_T_MAX/4/batch || memchr(s.buf,255,s.len)) {
        PyErr_SetString(PyExc_ValueError,"invalid size or scale");
        goto done;
    }
    active=PyMem_Malloc(channels*sizeof(*active));
    if (!active) {PyErr_NoMemory(); goto done;}
    out=PyBytes_FromStringAndSize(NULL,width*batch*4);
    if (!out) goto done;
    float *dst=(float*)PyBytes_AS_STRING(out);
    float table[256][16];
    for (int i=0;i<255;i++) {
        float power=ldexpf(1.f,i-127);
        for (int j=0;j<16;j++) table[i][j]=power*lut[j];
    }
    int invalid=0;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t b=0;b<batch;b++) {
        const float *x=(const float*)v.buf+b*channels;
        Py_ssize_t n=0;
        for (Py_ssize_t j=0;j<channels;j++) {
            if (!isfinite(x[j])) invalid=1;
            if (x[j]!=0) active[n++]=j;
        }
        for (Py_ssize_t i=0;i<width;i++) {
            const uint8_t *row=(const uint8_t*)p.buf+i*(channels/2);
            const uint8_t *exp=(const uint8_t*)s.buf+i*(channels/32);
            float y=0;
            for (Py_ssize_t k=0;k<n;k++) {
                const Py_ssize_t j=active[k];
                const unsigned int code=(row[j/2]>>((j&1)*4))&15;
                y+=x[j]*table[exp[j/32]][code];
            }
            dst[b*width+i]=y;
        }
    }
    Py_END_ALLOW_THREADS
    if (invalid) {
        Py_CLEAR(out);
        PyErr_SetString(PyExc_ValueError,"invalid activation");
    }
done:
    PyMem_Free(active);
    PyBuffer_Release(&v); PyBuffer_Release(&p); PyBuffer_Release(&s);
    return out;
}
