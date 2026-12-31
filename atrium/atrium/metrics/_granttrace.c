/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Diagnostic storage only. All recording methods use fixed startup allocations, retain existing Python
 * references, and return cached objects. Python's existing GIL owns the registry; native writers touch only
 * atomic timestamp words. Formatting runs on the diagnostic thread. Recycling follows callback completion/drop, first need (or its
 * cancellation), and group QUIET. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <time.h>
#include "_granttrace.h"

typedef struct {
    int64_t t[GT_FIELDS]; /* shared with the native poster */
    PyObject *ref, *group, *pointer, *wire, *previous, *current;
    Py_hash_t hash;
    Py_ssize_t next;
    int64_t batch, seq;
    int used, bound, dropped, returned, taken, granted, reported, need_done;
} Row;
typedef struct {
    PyObject_HEAD
    PyObject *raw;
    Py_ssize_t offset;
} WireView;
static int wire_buffer(WireView *self, Py_buffer *view, int flags) {
    return PyBuffer_FillInfo(view, (PyObject *)self, PyBytes_AS_STRING(self->raw) + self->offset,
                             PyBytes_GET_SIZE(self->raw) - self->offset, 1, flags);
}
static void wire_dealloc(WireView *self) {
    Py_XDECREF(self->raw); Py_TYPE(self)->tp_free((PyObject *)self);
}
static PyBufferProcs wire_buffers = {.bf_getbuffer = (getbufferproc)wire_buffer};
static PyTypeObject wire_type = { PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_granttrace.WireView", .tp_basicsize = sizeof(WireView), .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = PyType_GenericNew, .tp_dealloc = (destructor)wire_dealloc, .tp_as_buffer = &wire_buffers };
typedef struct {
    PyObject_HEAD
    Row *rows;
    Py_ssize_t *buckets;
    Py_ssize_t capacity, next, active;
    int stage;
    int64_t mono, real;
    uint64_t overflow, storage_allocations;
    PyObject *previous, *current;
    WireView *wire;
    int64_t pending[7], received_ns;
    int has_pending;
} Recorder;
static int64_t process_mono, process_real;
static PyObject *k_req, *k_t, *k_trace, *k_plan_id, *k_at_pick, *k_void, *k_replace, *s_plan, *s_admit, *s_idle;
static int64_t ns(clockid_t clock) {
    struct timespec t;
    clock_gettime(clock, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}
static Row *lookup(Recorder *self, PyObject *ref, int create) {
    if (!ref || !PyUnicode_Check(ref)) return NULL;
    Py_hash_t h = PyObject_Hash(ref);
    if (h == -1) return NULL;
    Py_ssize_t bucket = (size_t)h % self->capacity;
    for (Py_ssize_t at = self->buckets[bucket]; at >= 0; at = self->rows[at].next) {
        Row *r = self->rows + at;
        if (r->hash == h && PyObject_RichCompareBool(r->ref, ref, Py_EQ) == 1) return r;
    }
    if (!create) return NULL;
    if (self->next < 0) { ++self->overflow; return NULL; }
    Py_ssize_t at = self->next;
    Row *r = self->rows + at;
    self->next = r->next; r->next = self->buckets[bucket]; self->buckets[bucket] = at;
    memset(r->t, 0, sizeof r->t);
    r->ref = Py_NewRef(ref);
    r->hash = h; r->used = 1; r->bound = r->dropped = r->returned = r->taken = r->granted = 0;
    r->batch = r->seq = -1; r->reported = 0; r->need_done = 1;
    ++self->active;
    return r;
}
static Row *from_pointer(Recorder *self, PyObject *p) {
    if (p == Py_None) return NULL;
    Row *r = PyLong_AsVoidPtr(p);
    if (PyErr_Occurred()) return NULL;
    if (r < self->rows || r >= self->rows + self->capacity) {
        PyErr_SetString(PyExc_ValueError, "foreign grant trace row"); return NULL;
    }
    return r;
}
static void clear_row(Recorder *self, Row *r) {
    Py_ssize_t *link = self->buckets + (size_t)r->hash % self->capacity;
    while (*link != r - self->rows) link = &self->rows[*link].next;
    *link = r->next;
    Py_CLEAR(r->ref); Py_CLEAR(r->group); Py_CLEAR(r->previous); Py_CLEAR(r->current);
    r->used = 0; r->next = self->next; self->next = r - self->rows; --self->active;
}
static int init(Recorder *self, PyObject *args, PyObject *kw) {
    static char *names[] = {"capacity", "stage", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kw, "ni", names, &self->capacity, &self->stage)) return -1;
    if (self->capacity < 1) { PyErr_SetString(PyExc_ValueError, "positive trace capacity required"); return -1; }
    self->rows = PyMem_Calloc(self->capacity, sizeof(Row));
    self->buckets = PyMem_Malloc(self->capacity * sizeof(Py_ssize_t));
    if (!self->rows || !self->buckets) { PyErr_NoMemory(); return -1; }
    self->storage_allocations = 2;
    self->mono = process_mono; self->real = process_real;
    self->previous = Py_NewRef(s_idle); self->current = Py_NewRef(s_idle);
    self->wire = (WireView *)wire_type.tp_alloc(&wire_type, 0);
    if (!self->wire) return -1;
    ++self->storage_allocations;
    for (Py_ssize_t i = 0; i < self->capacity; ++i) {
        self->buckets[i] = -1;
        self->rows[i].next = i + 1 < self->capacity ? i + 1 : -1;
        self->rows[i].pointer = PyLong_FromVoidPtr(self->rows + i);
        self->rows[i].wire = PyByteArray_FromStringAndSize(NULL, 7 * sizeof(int64_t));
        if (!self->rows[i].pointer || !self->rows[i].wire) return -1;
        self->storage_allocations += 2;
    }
    return 0;
}
static void dealloc(Recorder *self) {
    for (Py_ssize_t i = 0; self->rows && i < self->capacity; ++i) {
        Row *r = self->rows + i;
        Py_XDECREF(r->ref); Py_XDECREF(r->group); Py_XDECREF(r->pointer); Py_XDECREF(r->wire);
        Py_XDECREF(r->previous); Py_XDECREF(r->current);
    }
    PyMem_Free(self->rows); PyMem_Free(self->buckets);
    Py_XDECREF(self->previous); Py_XDECREF(self->current); Py_XDECREF(self->wire);
    Py_TYPE(self)->tp_free((PyObject *)self);
}
static PyObject *bind_row(Recorder *self, PyObject *const *a, Py_ssize_t n) {
    if (n != 4 && n != 5) { PyErr_SetString(PyExc_TypeError, "bind(ref, group, batch, sequence, need_expected=False)"); return NULL; }
    Row *r = lookup(self, a[0], 1);
    if (!r) { if (PyErr_Occurred()) return NULL; Py_RETURN_NONE; }
    Py_XSETREF(r->group, Py_NewRef(a[1]));
    r->batch = PyLong_AsLongLong(a[2]); r->seq = PyLong_AsLongLong(a[3]); r->bound = 1;
    r->need_done = n == 4 || a[4] != Py_True;
    if (PyErr_Occurred()) return NULL;
    return Py_NewRef(r->pointer);
}
static PyObject *hand(Recorder *self, PyObject *ref) {
    Row *r = lookup(self, ref, 1);
    if (r) gt_first(r->t, GT_HAND, ns(CLOCK_MONOTONIC));
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}
static PyObject *batch_stamp(Recorder *self, PyObject *const *a, Py_ssize_t n) {
    if (n != 2 || !PyList_Check(a[0])) { PyErr_SetString(PyExc_TypeError, "batch(rows, field)"); return NULL; }
    int field = PyLong_AsLong(a[1]);
    if (field != GT_FORWARD && field != GT_NEED) { PyErr_SetString(PyExc_ValueError, "forward/need field required"); return NULL; }
    int64_t now = ns(CLOCK_MONOTONIC);
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(a[0]); ++i) {
        Row *r = from_pointer(self, PyList_GET_ITEM(a[0], i));
        if (r) { gt_first(r->t, field, now); if (field == GT_NEED) r->need_done = 1; }
    }
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}
static PyObject *cancel_need(Recorder *self, PyObject *rows) {
    if (!PyList_Check(rows)) { PyErr_SetString(PyExc_TypeError, "cancel_need(rows)"); return NULL; }
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(rows); ++i) {
        Row *r = from_pointer(self, PyList_GET_ITEM(rows, i));
        if (r) r->need_done = 1;
    }
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}
static PyObject *enter(Recorder *self, PyObject *ptr) {
    Row *r = from_pointer(self, ptr);
    if (r && !__atomic_load_n(r->t + GT_LATE, __ATOMIC_ACQUIRE)) {
        gt_first(r->t, GT_LATE, ns(CLOCK_MONOTONIC));
        Py_XSETREF(r->previous, Py_NewRef(self->previous));
        Py_XSETREF(r->current, Py_NewRef(self->current));
    }
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}
/* Preparation can precede a batch binding, or run after it: never overwrite the group's lifetime anchor. */
static PyObject *prepare(Recorder *self, PyObject *ref) {
    Row *r = lookup(self, ref, 1);
    if (PyErr_Occurred()) return NULL;
    return enter(self, r ? r->pointer : Py_None);
}
static PyObject *returned(Recorder *self, PyObject *const *a, Py_ssize_t n) {
    if (n != 2 && n != 3) { PyErr_SetString(PyExc_TypeError, "returned(row, taken, valid=True)"); return NULL; }
    Row *r = from_pointer(self, a[0]);
    if (r) { gt_first(r->t, GT_RETURN, ns(CLOCK_MONOTONIC)); r->taken = a[1] == Py_True; r->granted = r->taken && (n == 2 || a[2] == Py_True); r->returned = 1; }
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}
static PyObject *abort_row(Recorder *self, PyObject *ptr) {
    Row *r = from_pointer(self, ptr);
    if (r) { gt_first(r->t, GT_DONE, 1); r->dropped = 1; }
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}
static PyObject *retire(Recorder *self, PyObject *unused) {
    (void)unused;
    for (Py_ssize_t i = 0; i < self->capacity; ++i) {
        Row *r = self->rows + i;
        if (r->used != 1) continue;
        if (r->bound) r->dropped = 1;
        else clear_row(self, r);
    }
    Py_RETURN_NONE;
}
static PyObject *task(Recorder *self, PyObject *tag) {
    Py_SETREF(self->previous, self->current); self->current = Py_NewRef(tag);
    Py_RETURN_NONE;
}
static PyObject *drop(Recorder *self, PyObject *ref) {
    Row *r = lookup(self, ref, 0);
    if (r) { r->dropped = 1; if (!r->bound) clear_row(self, r); }
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}
/* The wire payload is little-endian signed nanoseconds: sender ADMIT, sender anchor pair,
 * service receive, service send, service anchor pair. Encoding uses msgpack's existing binary path. */
static void put64(char *p, int64_t v) { for (int i = 0; i < 8; ++i) p[i] = (uint64_t)v >> (8 * i); }
static int64_t get64(const char *p) {
    uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= (uint64_t)(unsigned char)p[i] << (8 * i); return (int64_t)v;
}
static const int wire_fields[] = {GT_ADMIT, GT_SENDER_MONO, GT_SENDER_REAL, GT_SERVICE_RX, GT_SERVICE_TX,
                                 GT_SERVICE_MONO, GT_SERVICE_REAL};
/* A cached buffer view strips the diagnostic envelope without creating a Python slice or metadata object.
 * The caller decodes synchronously before its next unwrap. The original msgpack body is unchanged. */
static PyObject *unwrap(Recorder *self, PyObject *raw) {
    if (!PyBytes_Check(raw)) { PyErr_SetString(PyExc_TypeError, "wire bytes required"); return NULL; }
    self->received_ns = ns(CLOCK_MONOTONIC);
    self->has_pending = PyBytes_GET_SIZE(raw) >= 64 && !memcmp(PyBytes_AS_STRING(raw), "ATGT\1\0\0\0", 8);
    if (self->has_pending)
        for (int j = 0; j < 7; ++j) self->pending[j] = get64(PyBytes_AS_STRING(raw) + 8 + 8*j);
    Py_XSETREF(self->wire->raw, Py_NewRef(raw));
    self->wire->offset = self->has_pending ? 64 : 0;
    return Py_NewRef(self->wire);
}
static void pack(Row *r) {
    char *p = PyByteArray_AS_STRING(r->wire);
    const int fields[] = {GT_ADMIT, GT_SENDER_MONO, GT_SENDER_REAL, GT_SERVICE_RX, GT_SERVICE_TX,
                          GT_SERVICE_MONO, GT_SERVICE_REAL};
    for (int j = 0; j < 7; ++j) put64(p + 8*j, r->t[fields[j]]);
}
static void unpack(Row *r, PyObject *msg) {
    PyObject *b = PyDict_GetItemWithError(msg, k_trace);
    if (!b || (!PyBytes_Check(b) && !PyByteArray_Check(b))) return;
    Py_ssize_t n = PyBytes_Check(b) ? PyBytes_GET_SIZE(b) : PyByteArray_GET_SIZE(b);
    if (n != 56) return;
    const char *p = PyBytes_Check(b) ? PyBytes_AS_STRING(b) : PyByteArray_AS_STRING(b);
    const int fields[] = {GT_ADMIT, GT_SENDER_MONO, GT_SENDER_REAL, GT_SERVICE_RX, GT_SERVICE_TX,
                          GT_SERVICE_MONO, GT_SERVICE_REAL};
    for (int j = 0; j < 7; ++j) r->t[fields[j]] = get64(p + 8*j);
}
static PyObject *admit(Recorder *self, PyObject *msg) {
    Row *r = lookup(self, PyDict_GetItemWithError(msg, k_req), 1);
    if (r) {
        r->t[GT_ADMIT] = ns(CLOCK_MONOTONIC);
        r->t[GT_SENDER_MONO] = self->mono; r->t[GT_SENDER_REAL] = self->real;
        pack(r);
        if (PyDict_SetItem(msg, k_trace, r->wire)) return NULL;
    }
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}
static int pick_plan(PyObject *msg) {
    PyObject *type = PyDict_GetItemWithError(msg, k_t);
    PyObject *voided = PyDict_GetItemWithError(msg, k_void), *replace = PyDict_GetItemWithError(msg, k_replace);
    return type && PyObject_RichCompareBool(type, s_plan, Py_EQ) == 1 &&
           PyDict_GetItemWithError(msg, k_plan_id) && (!voided || !PyObject_IsTrue(voided)) &&
           (!replace || replace == Py_None);
}
static PyObject *received(Recorder *self, PyObject *msg) {
    if (pick_plan(msg)) {
        int64_t now = self->received_ns ? self->received_ns : ns(CLOCK_MONOTONIC);
        Row *r = lookup(self, PyDict_GetItemWithError(msg, k_req), 1);
        if (r) {
            if (self->has_pending) for (int j = 0; j < 7; ++j) r->t[wire_fields[j]] = self->pending[j];
            else unpack(r, msg);
            gt_first(r->t, GT_PLAN, now);
        }
    }
    self->received_ns = 0; self->has_pending = 0;
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}
static PyObject *service_receive(Recorder *self, PyObject *msg) {
    PyObject *type = PyDict_GetItemWithError(msg, k_t);
    if (type && PyObject_RichCompareBool(type, s_admit, Py_EQ) == 1 && PyDict_GetItemWithError(msg, k_at_pick)) {
        Row *r = lookup(self, PyDict_GetItemWithError(msg, k_req), 1);
        if (r) { unpack(r, msg); r->t[GT_SERVICE_RX] = ns(CLOCK_MONOTONIC);
            r->t[GT_SERVICE_MONO] = self->mono; r->t[GT_SERVICE_REAL] = self->real; }
    }
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}
static PyObject *service_send(Recorder *self, PyObject *msg) {
    if (pick_plan(msg)) {
        Row *r = lookup(self, PyDict_GetItemWithError(msg, k_req), 0);
        if (r) {
            r->t[GT_SERVICE_TX] = ns(CLOCK_MONOTONIC); pack(r);
            return Py_NewRef(r->wire);
        }
    }
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}
/* Only the diagnostic consumer calls this. Retain a row through both callback completion/drop and QUIET,
 * so neither a late grant nor a native fence observer can write into a recycled request's row. */
static PyObject *drain(Recorder *self, PyObject *unused) {
    (void)unused;
    PyObject *out = PyList_New(0);
    if (!out) return NULL;
    for (Py_ssize_t i = 0; i < self->capacity; ++i) {
        Row *r = self->rows + i;
        if (r->used != 1 || !r->bound) continue;
        int done = 0;
        if (r->need_done && (r->returned || r->dropped) && __atomic_load_n(r->t + GT_DONE, __ATOMIC_ACQUIRE)) {
            PyObject *quiet = PyObject_GetAttrString(r->group, "quiet");
            if (!quiet) { Py_DECREF(out); return NULL; }
            done = PyObject_IsTrue(quiet); Py_DECREF(quiet);
        }
        /* An expired request whose forward reached its first need is visible even if the pool is stalled.
         * Retain the row for any later callback and native writer, but emit it only once. */
        int expired_need = __atomic_load_n(r->t + GT_EXPIRE, __ATOMIC_ACQUIRE) &&
                           __atomic_load_n(r->t + GT_NEED, __ATOMIC_ACQUIRE);
        if (r->reported) { if (done) clear_row(self, r); continue; }
        if (!done && !expired_need) continue;
        PyObject *times = PyTuple_New(GT_FIELDS);
        if (!times) { Py_DECREF(out); return NULL; }
        for (int j = 0; j < GT_FIELDS; ++j)
            PyTuple_SET_ITEM(times, j, PyLong_FromLongLong(__atomic_load_n(r->t+j, __ATOMIC_ACQUIRE)));
        PyObject *entry = Py_BuildValue("OLLNiiiOO", r->ref, (long long)r->batch, (long long)r->seq,
                                       times, r->taken, r->returned, r->granted,
                                       r->previous ? r->previous : self->previous,
                                       r->current ? r->current : self->current);
        if (!entry || PyList_Append(out, entry)) { Py_XDECREF(entry); Py_DECREF(out); return NULL; }
        Py_DECREF(entry); r->reported = 1;
        if (done) clear_row(self, r);
    }
    return out;
}
static PyObject *info(Recorder *self, PyObject *unused) {
    (void)unused;
    return Py_BuildValue("(LLKKni)", (long long)self->mono, (long long)self->real,
                         self->storage_allocations, self->overflow, self->active, self->stage);
}
static PyMethodDef methods[] = {
    {"bind", (PyCFunction)bind_row, METH_FASTCALL, NULL},
    {"prepare", (PyCFunction)prepare, METH_O, NULL},
    {"batch", (PyCFunction)batch_stamp, METH_FASTCALL, NULL}, {"unwrap", (PyCFunction)unwrap, METH_O, NULL},
    {"cancel_need", (PyCFunction)cancel_need, METH_O, NULL},
    {"hand", (PyCFunction)hand, METH_O, NULL}, {"enter", (PyCFunction)enter, METH_O, NULL},
    {"returned", (PyCFunction)returned, METH_FASTCALL, NULL}, {"task", (PyCFunction)task, METH_O, NULL},
    {"retire", (PyCFunction)retire, METH_NOARGS, NULL},
    {"abort", (PyCFunction)abort_row, METH_O, NULL},
    {"drop", (PyCFunction)drop, METH_O, NULL}, {"admit", (PyCFunction)admit, METH_O, NULL},
    {"received", (PyCFunction)received, METH_O, NULL},
    {"service_receive", (PyCFunction)service_receive, METH_O, NULL},
    {"service_send", (PyCFunction)service_send, METH_O, NULL},
    {"drain", (PyCFunction)drain, METH_NOARGS, NULL}, {"info", (PyCFunction)info, METH_NOARGS, NULL}, {NULL}
};
static PyTypeObject type = { PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_granttrace.Recorder", .tp_basicsize = sizeof(Recorder), .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = PyType_GenericNew, .tp_init = (initproc)init, .tp_dealloc = (destructor)dealloc, .tp_methods = methods };
static struct PyModuleDef module = { PyModuleDef_HEAD_INIT, "_granttrace", NULL, -1, NULL };
PyMODINIT_FUNC PyInit__granttrace(void) {
    if (PyType_Ready(&type) < 0 || PyType_Ready(&wire_type) < 0) return NULL;
    process_mono = ns(CLOCK_MONOTONIC); process_real = ns(CLOCK_REALTIME);
    k_req = PyUnicode_InternFromString("req"); k_t = PyUnicode_InternFromString("t");
    k_trace = PyUnicode_InternFromString("grant_trace"); k_plan_id = PyUnicode_InternFromString("plan_id");
    k_void = PyUnicode_InternFromString("void"); k_replace = PyUnicode_InternFromString("replace");
    k_at_pick = PyUnicode_InternFromString("at_pick"); s_plan = PyUnicode_InternFromString("plan");
    s_admit = PyUnicode_InternFromString("admit"); s_idle = PyUnicode_InternFromString("idle");
    PyObject *m = PyModule_Create(&module);
    if (m && PyModule_AddObjectRef(m, "Recorder", (PyObject *)&type)) { Py_DECREF(m); return NULL; }
    return m;
}
