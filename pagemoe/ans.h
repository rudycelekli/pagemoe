// Byte-oriented range ANS for independently addressable scale rows.
// A complete probability table and a normalized terminal state are mandatory.
#define PREC 14
#define TOTAL (1u << PREC)
#define FLOOR (1u << 23)
static PyObject *codec(PyObject *self, PyObject *args) {
    Py_buffer data, table;
    Py_ssize_t width;
    int decode;
    if (!PyArg_ParseTuple(args, "y*y*np", &data, &table, &width, &decode)) return NULL;
    PyObject *result=NULL;
    uint32_t freq[256], base[256], total=0;
    uint8_t lookup[TOTAL];
    const uint8_t *t=table.buf, *src=data.buf;
    if (table.len!=512 || width<1 || width>65536) goto invalid;
    for (int k=0;k<256;k++) {
        freq[k]=t[k*2]+256u*t[k*2+1];
        if (!freq[k] || freq[k]>TOTAL-total) goto invalid;
        base[k]=total;
        if (decode) memset(lookup+total,k,freq[k]);
        total+=freq[k];
    }
    if (total!=TOTAL) goto invalid;
    uint32_t state=FLOOR;
    if (!decode) {
        if (data.len!=width) goto invalid;
        // With 14-bit frequencies at most two renormalization bytes per symbol.
        Py_ssize_t capacity=width*2+4, at=capacity;
        uint8_t *buf=PyMem_Malloc(capacity);
        if (!buf) {PyErr_NoMemory();goto done;}
        for (Py_ssize_t i=width;i>0;i--) {
            uint8_t sym=src[i-1];
            uint32_t f=freq[sym], high=((FLOOR>>PREC)<<8)*f;
            while (state>=high) {buf[--at]=(uint8_t)state; state>>=8;}
            state=((state/f)<<PREC)+(state%f)+base[sym];
        }
        for(int i=0;i<4;i++) {buf[--at]=(uint8_t)state;state>>=8;}
        result=PyBytes_FromStringAndSize((char*)buf+at,capacity-at);
        PyMem_Free(buf);
    } else {
        if(data.len<4 || data.len>width*2+4) goto invalid;
        state=0;
        for(int i=0;i<4;i++) state=(state<<8)|src[i];
        if(state<FLOOR || state>=(FLOOR<<8)) goto invalid;
        Py_ssize_t at=4;
        result=PyBytes_FromStringAndSize(NULL,width);
        if(!result) goto done;
        uint8_t *out=(uint8_t*)PyBytes_AS_STRING(result);
        for(Py_ssize_t i=0;i<width;i++) {
            uint32_t slot=state&(TOTAL-1);
            uint8_t sym=lookup[slot];
            out[i]=sym;
            state=freq[sym]*(state>>PREC)+slot-base[sym];
            while(state<FLOOR) {
                if(at>=data.len) goto invalid;
                state=(state<<8)|src[at++];
            }
        }
        if(state!=FLOOR || at!=data.len) goto invalid;
    }
    goto done;
invalid:
    Py_CLEAR(result);
    PyErr_SetString(PyExc_ValueError,"invalid rANS row or model");
done:
    PyBuffer_Release(&data);PyBuffer_Release(&table);
    return result;
}
