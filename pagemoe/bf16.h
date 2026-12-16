// Exact BF16 cache pages. Internal immutable buffers, 1..2^20 elements.
// Split sign+fraction from exponent. A four-bit exponent offset covers the
// most populated 16 consecutive values. Store exceptions as index24 + exp8.
#define BF_MAX (1u << 20)
static PyObject *pack_bf16(PyObject *self, PyObject *args) {
    PyObject *obj;
    if (!PyArg_ParseTuple(args,"S",&obj)) return NULL;
    const uint8_t *src=(const uint8_t*)PyBytes_AS_STRING(obj);
    Py_ssize_t len=PyBytes_GET_SIZE(obj);
    if (len<=0 || len%2 || len>2*BF_MAX) {
        PyErr_SetString(PyExc_ValueError,"invalid BF16 block"); return NULL;
    }
    uint32_t n=(uint32_t)len/2, counts[256]={0}, best=0, start=0, mass=0;
    for (uint32_t i=0;i<n;i++) counts[(src[2*i]>>7)|(src[2*i+1]<<1 & 255)]++;
    for (uint32_t i=0;i<256;i++) {
        mass+=counts[i];
        if (i>=16) mass-=counts[i-16];
        if (i>=15 && mass>best) { best=mass; start=i-15; }
    }
    uint32_t main=1+n+(n+1)/2, total=main+4*(n-best);
    if (total>=2*n) return PyBytes_FromStringAndSize((const char*)src,len);
    PyObject *result=PyBytes_FromStringAndSize(NULL,total);
    if (!result) return NULL;
    uint8_t *out=(uint8_t*)PyBytes_AS_STRING(result);
    out[0]=(uint8_t)start;
    uint32_t cursor=main;
    for (uint32_t i=0;i<n;i++) {
        uint8_t lo=src[2*i],hi=src[2*i+1];
        uint8_t e=(uint8_t)((hi<<1)|(lo>>7));
        out[1+i]=(lo&127)|(hi&128);
        uint32_t code=(uint32_t)e-start;
        if (code>15) {
            out[cursor++]=(uint8_t)i;
            out[cursor++]=(uint8_t)(i>>8);
            out[cursor++]=(uint8_t)(i>>16);
            out[cursor++]=e;
            code=0;
        }
        if (i&1) out[1+n+i/2]|=(uint8_t)(code<<4);
        else out[1+n+i/2]=(uint8_t)code;
    }
    return result;
}

static PyObject *expand_bf16(PyObject *self, PyObject *args) {
    PyObject *obj, *result=NULL;
    Py_ssize_t count;
    Py_buffer dest={0};
    if (!PyArg_ParseTuple(args,"Sn|w*",&obj,&count,&dest)) return NULL;
    const uint8_t *src=(const uint8_t*)PyBytes_AS_STRING(obj);
    Py_ssize_t len=PyBytes_GET_SIZE(obj);
    if (count<1 || count>BF_MAX || len>count*2) goto invalid;
    uint32_t n=(uint32_t)count, main=1+n+(n+1)/2;
    int raw=len==count*2;
    if (!raw && (len<main || (len-main)%4 || src[0]>240)) goto invalid;
    uint32_t *y;
    if (dest.obj) {
        if (!aligned4(dest) || dest.len!=count*4) goto invalid;
        y=(uint32_t*)dest.buf;
    } else {
        result=PyBytes_FromStringAndSize(NULL,4*count);
        if (!result) return NULL;
        y=(uint32_t*)PyBytes_AS_STRING(result);
    }
    if (raw) {
        for (uint32_t i=0;i<n;i++) y[i]=((uint32_t)src[2*i]<<16)|((uint32_t)src[2*i+1]<<24);
        goto done;
    }
    uint32_t base=src[0];
    const uint8_t *sign=src+1, *exp=sign+n;
    // Two outputs per byte. Avoid a variable shift on every weight.
    for (uint32_t j=0;j<n/2;j++) {
        uint32_t x=sign[2*j], z=sign[2*j+1], pair=exp[j];
        y[2*j]=((x&128)<<24)|((base+(pair&15))<<23)|((x&127)<<16);
        y[2*j+1]=((z&128)<<24)|((base+(pair>>4))<<23)|((z&127)<<16);
    }
    if (n&1) {
        uint32_t x=sign[n-1], e=base+(exp[n/2]&15);
        y[n-1]=((x&128)<<24)|(e<<23)|((x&127)<<16);
    }
    uint32_t next=0;
    for (uint32_t j=main;j<(uint32_t)len;j+=4) {
        uint32_t i=src[j]|(src[j+1]<<8)|(src[j+2]<<16);
        uint32_t e=src[j+3];
        if (i<next || i>=n || e-base<=15 || ((exp[i/2]>>(4*(i&1)))&15)) goto invalid;
        next=i+1;
        y[i]=(y[i]&0x807f0000u)|(e<<23);
    }
done:
    if (dest.obj) { PyBuffer_Release(&dest); Py_RETURN_NONE; }
    return result;
invalid:
    if (dest.obj) PyBuffer_Release(&dest);
    Py_XDECREF(result);
    PyErr_SetString(PyExc_ValueError,"invalid BF16 cache payload");
    return NULL;
}
