// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Scheduler-owned value/SID index. No read-state partition, mutex or interpreter-lock release.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <map>
#include <unordered_map>
#include <vector>
#include <cstring>
#include <cstdint>

struct Node;
struct Less {
    bool operator()(PyObject *a, PyObject *b) const { return PyObject_RichCompareBool(a, b, Py_LT) == 1; }
};
using Values = std::map<PyObject *, Node *, Less>;
using Sids = std::map<Py_ssize_t, Node *>;
struct Order { Values values; Sids sids; std::unordered_map<PyObject *, Node *> nodes; Py_ssize_t visited = 0; };
struct Node {
    PyObject *run, *key; Py_ssize_t s0, n; Values::iterator value; Sids::iterator sid;
    PyObject *pages; const char *data;  // immutable NumPy IDs; prefix shrink retains the base, upper split is new
};
static Order *order_of(PyObject *p) { return static_cast<Order *>(PyCapsule_GetPointer(p, "tier.order")); }
static void erase(Order *o, Node *n) {
    o->values.erase(n->value); o->sids.erase(n->sid); o->nodes.erase(n->run);
    Py_DECREF(n->pages); Py_DECREF(n->key); Py_DECREF(n->run); delete n;
}
// A run the index does not hold, or a second live run at one first SID, raises KeyError instead of aborting.
static Node *node_of(Order *o, PyObject *run) {
    auto it = o->nodes.find(run);
    if (it != o->nodes.end()) return it->second;
    PyErr_SetString(PyExc_KeyError, "tier run is not in the index");
    return nullptr;
}
static void drop_order(PyObject *p) {
    Order *o = order_of(p);
    while (!o->nodes.empty()) erase(o, o->nodes.begin()->second);
    delete o;
}
static PyObject *new_order(PyObject *, PyObject *) {
    return PyCapsule_New(new Order(), "tier.order", drop_order);
}
static bool key_ok(PyObject *key) {
    if (PyLong_CheckExact(key) || PyFloat_CheckExact(key) || PyBool_Check(key)) return true;
    if (!PyTuple_CheckExact(key)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(key); ++i)
        if (!key_ok(PyTuple_GET_ITEM(key, i))) return false;
    return true;
}
static PyObject *update(PyObject *, PyObject *args) {
    PyObject *op, *run, *key; Py_ssize_t s0, size;
    if (!PyArg_ParseTuple(args, "OOOnn", &op, &run, &key, &s0, &size)) return nullptr;
    Order *o = order_of(op); if (!o) return nullptr;
    // Only builtins compare here: an index operation cannot run Python callbacks or release the GIL.
    if (!key_ok(key)) { PyErr_SetString(PyExc_TypeError, "tier priority must contain builtin numeric tuples"); return nullptr; }
    auto old = o->nodes.find(run);
    Node *n;
    if (old == o->nodes.end()) {
        PyObject *pages = PyObject_GetAttrString(run, "pages");
        if (!pages) return nullptr;
        Py_buffer source;
        if (PyObject_GetBuffer(pages, &source, PyBUF_SIMPLE) < 0) { Py_DECREF(pages); return nullptr; }
        const char *data = static_cast<const char *>(source.buf);
        PyBuffer_Release(&source);
        auto sid = o->sids.emplace(s0, nullptr);
        if (!sid.second) {
            Py_DECREF(pages);
            PyObject *k = PyLong_FromSsize_t(s0);
            if (k) { PyErr_SetObject(PyExc_KeyError, k); Py_DECREF(k); }
            return nullptr;
        }
        n = new Node{run, key, s0, size, {}, {}, pages, data};
        Py_INCREF(run); Py_INCREF(key);
        o->nodes.emplace(run, n);
        sid.first->second = n;
        n->sid = sid.first;
    } else {
        n = old->second;
        o->values.erase(n->value);
        Py_INCREF(key); Py_DECREF(n->key);
        n->key = key; n->n = size;
    }
    n->value = o->values.emplace(key, n).first;
    auto next = std::next(n->value);
    PyObject *out = next == o->values.end() ? Py_None : next->second->run;
    Py_INCREF(out); return out;
}
static PyObject *resize(PyObject *, PyObject *args) {
    PyObject *op, *run; Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "OOn", &op, &run, &n)) return nullptr;
    Order *o = order_of(op); if (!o) return nullptr;
    Node *v = node_of(o, run); if (!v) return nullptr;
    v->n = n;
    Py_RETURN_NONE;
}
static PyObject *remove_node(PyObject *, PyObject *args) {
    PyObject *op, *run;
    if (!PyArg_ParseTuple(args, "OO", &op, &run)) return nullptr;
    Order *o = order_of(op); if (!o) return nullptr;
    Node *v = node_of(o, run); if (!v) return nullptr;
    erase(o, v);
    Py_RETURN_NONE;
}
static PyObject *value(PyObject *, PyObject *args) {
    PyObject *op, *run;
    if (!PyArg_ParseTuple(args, "OO", &op, &run)) return nullptr;
    Order *o = order_of(op); if (!o) return nullptr;
    Node *v = node_of(o, run); if (!v) return nullptr;
    PyObject *out = PyTuple_GET_ITEM(v->key, 0);
    Py_INCREF(out); return out;
}
static PyObject *find(PyObject *, PyObject *args) {
    PyObject *op; Py_ssize_t sid;
    if (!PyArg_ParseTuple(args, "On", &op, &sid)) return nullptr;
    Order *o = order_of(op); if (!o) return nullptr;
    auto it = o->sids.upper_bound(sid);
    PyObject *out = it == o->sids.begin() ? Py_None : std::prev(it)->second->run;
    Py_INCREF(out); return out;
}
static PyObject *span(PyObject *, PyObject *args) {
    PyObject *op; Py_ssize_t a, n;
    if (!PyArg_ParseTuple(args, "Onn", &op, &a, &n)) return nullptr;
    Order *o = order_of(op); if (!o) return nullptr;
    auto it = o->sids.upper_bound(a);
    if (it != o->sids.begin()) --it;
    PyObject *out = PyList_New(0); if (!out) return nullptr;
    for (; it != o->sids.end() && it->first < a + n; ++it) {
        Node *v = it->second;
        if (v->s0 + v->n > a && PyList_Append(out, v->run) < 0) { Py_DECREF(out); return nullptr; }
    }
    return out;
}
static bool map_span(Order *o, Py_ssize_t a, Py_ssize_t n, char *&write) {
    auto it = o->sids.upper_bound(a);
    if (it != o->sids.begin()) --it;
    Py_ssize_t x = a;
    for (; x < a + n && it != o->sids.end(); ++it) {
        Node *v = it->second;
        if (!(v->s0 <= x && x < v->s0 + v->n)) break;
        Py_ssize_t end = std::min(a + n, v->s0 + v->n), bytes = (end - x) * sizeof(int64_t);
        memcpy(write, v->data + (x - v->s0) * sizeof(int64_t), bytes);
        write += bytes; x = end;
    }
    if (x == a + n) return true;
    PyObject *key = PyLong_FromSsize_t(x);
    if (key) { PyErr_SetObject(PyExc_KeyError, key); Py_DECREF(key); }
    return false;
}
static PyObject *map_pages(PyObject *, PyObject *args) {
    PyObject *op, *ranges, *out;
    if (!PyArg_ParseTuple(args, "OOO", &op, &ranges, &out)) return nullptr;
    Order *o = order_of(op); if (!o) return nullptr;
    Py_buffer dst;
    if (PyObject_GetBuffer(out, &dst, PyBUF_WRITABLE) < 0) return nullptr;
    char *write = static_cast<char *>(dst.buf);
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(ranges); ++i) {
        PyObject *range = PyTuple_GET_ITEM(ranges, i);
        Py_ssize_t a = PyLong_AsSsize_t(PyTuple_GET_ITEM(range, 0));
        Py_ssize_t n = PyLong_AsSsize_t(PyTuple_GET_ITEM(range, 1));
        if (!map_span(o, a, n, write)) { PyBuffer_Release(&dst); return nullptr; }
    }
    PyBuffer_Release(&dst); Py_RETURN_NONE;
}
static Py_ssize_t held_prefix(Order *o, Py_ssize_t a, Py_ssize_t n) {
    auto it = o->sids.upper_bound(a);
    if (it != o->sids.begin()) --it;
    Py_ssize_t x = a;
    for (; x < a + n && it != o->sids.end(); ++it) {
        Node *v = it->second;
        if (!(v->s0 <= x && x < v->s0 + v->n)) break;
        x = v->s0 + v->n;
    }
    return std::min(x, a + n) - a;
}
static PyObject *lead(PyObject *, PyObject *args) {
    PyObject *op; Py_ssize_t a, n;
    if (!PyArg_ParseTuple(args, "Onn", &op, &a, &n)) return nullptr;
    Order *o = order_of(op); if (!o) return nullptr;
    return PyLong_FromSsize_t(held_prefix(o, a, n));
}
static bool source_span(PyObject *range, Py_ssize_t lo, Py_ssize_t hi,
                        Py_ssize_t &start, Py_ssize_t &sid, Py_ssize_t &count) {
    Py_ssize_t a = PyLong_AsSsize_t(PyTuple_GET_ITEM(range, 0));
    Py_ssize_t n = PyLong_AsSsize_t(PyTuple_GET_ITEM(range, 2));
    start = std::max(a, lo); count = std::min(a + n, hi) - start;
    sid = PyLong_AsSsize_t(PyTuple_GET_ITEM(range, 1)) + start - a;
    return count > 0;
}
static PyObject *source_prefix(PyObject *, PyObject *args) {
    PyObject *op, *ranges; Py_ssize_t lo, hi;
    if (!PyArg_ParseTuple(args, "OOnn", &op, &ranges, &lo, &hi)) return nullptr;
    Order *o = order_of(op); if (!o) return nullptr;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(ranges); ++i) {
        Py_ssize_t start, sid, n;
        if (!source_span(PyTuple_GET_ITEM(ranges, i), lo, hi, start, sid, n)) continue;
        Py_ssize_t held = held_prefix(o, sid, n);
        if (held != n) return PyLong_FromSsize_t(start + held);
    }
    return PyLong_FromSsize_t(hi);
}
static PyObject *map_source(PyObject *, PyObject *args) {
    PyObject *op, *ranges, *out; Py_ssize_t lo, hi;
    if (!PyArg_ParseTuple(args, "OOnnO", &op, &ranges, &lo, &hi, &out)) return nullptr;
    Order *o = order_of(op); if (!o) return nullptr;
    Py_buffer dst;
    if (PyObject_GetBuffer(out, &dst, PyBUF_WRITABLE) < 0) return nullptr;
    char *write = static_cast<char *>(dst.buf);
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(ranges); ++i) {
        Py_ssize_t start, sid, n;
        if (!source_span(PyTuple_GET_ITEM(ranges, i), lo, hi, start, sid, n)) continue;
        if (!map_span(o, sid, n, write)) { PyBuffer_Release(&dst); return nullptr; }
    }
    PyBuffer_Release(&dst); Py_RETURN_NONE;
}
static PyObject *select_nodes(PyObject *, PyObject *args) {
    PyObject *op; Py_ssize_t count;
    if (!PyArg_ParseTuple(args, "On", &op, &count)) return nullptr;
    Order *o = order_of(op); if (!o) return nullptr;
    Py_ssize_t rows = 0, left = count;
    for (auto it = o->values.begin(); left > 0 && it != o->values.end(); ++it) {
        left -= std::min(left, it->second->n); ++rows;
    }
    PyObject *out = PyBytes_FromStringAndSize(nullptr, rows * 2 * sizeof(int64_t));
    if (!out) return nullptr;
    auto *data = reinterpret_cast<int64_t *>(PyBytes_AS_STRING(out));
    o->visited = 2 * rows;  // count both sizing and filling traversals, each over chosen runs only
    for (auto it = o->values.begin(); count > 0 && it != o->values.end(); ++it) {
        Node *n = it->second;
        Py_ssize_t take = std::min(count, n->n);
        *data++ = n->s0 + n->n - take; *data++ = take; count -= take;
    }
    return out;
}

// Cuts pages from run ends in one pass: the given (k, 2) int64 rows (first SID, count; each a run's end), or with rows
// None select's rows for ``count``. Stops at the first row that is no indexed run's end (the caller frees it its own
// way). Returns (rows applied, their pages in row order, [(run, count, removed)]); a run cut to nothing leaves.
static PyObject *take_ends(PyObject *, PyObject *args) {
    PyObject *op, *ranges; Py_ssize_t count;
    if (!PyArg_ParseTuple(args, "OOn", &op, &ranges, &count)) return nullptr;
    Order *o = order_of(op); if (!o) return nullptr;
    std::vector<int64_t> rows;
    if (ranges == Py_None) {
        for (auto it = o->values.begin(); count > 0 && it != o->values.end(); ++it) {
            Node *n = it->second;
            Py_ssize_t take = std::min(count, n->n);
            rows.push_back(n->s0 + n->n - take); rows.push_back(take); count -= take;
        }
        o->visited = static_cast<Py_ssize_t>(rows.size() / 2);
    } else {
        Py_buffer src;
        if (PyObject_GetBuffer(ranges, &src, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) return nullptr;
        bool ok = src.itemsize == 8 && src.len % 16 == 0 && src.format &&
                  (src.format[0] == 'q' || src.format[0] == 'l');
        if (ok) rows.assign(static_cast<int64_t *>(src.buf), static_cast<int64_t *>(src.buf) + src.len / 8);
        PyBuffer_Release(&src);
        if (!ok) {
            PyErr_SetString(PyExc_TypeError, "tier rows must be a C-contiguous (k, 2) int64 array");
            return nullptr;
        }
    }
    Py_ssize_t total = 0, applied = 0, written = 0;
    for (size_t i = 1; i < rows.size(); i += 2) total += rows[i];
    PyObject *pages = PyByteArray_FromStringAndSize(nullptr, total * sizeof(int64_t));  // (writable, as NumPy's)
    PyObject *touched = PyList_New(0);
    if (!pages || !touched) { Py_XDECREF(pages); Py_XDECREF(touched); return nullptr; }
    char *write = PyByteArray_AS_STRING(pages);
    for (; 2 * static_cast<size_t>(applied) < rows.size(); ++applied) {
        Py_ssize_t a = rows[2 * applied], n = rows[2 * applied + 1];
        auto it = o->sids.upper_bound(a + n - 1);
        if (n <= 0 || it == o->sids.begin()) break;
        Node *v = std::prev(it)->second;
        if (v->s0 + v->n != a + n || n > v->n) break;
        memcpy(write, v->data + (v->n - n) * sizeof(int64_t), n * sizeof(int64_t));
        write += n * sizeof(int64_t); written += n;
        bool removed = n == v->n;
        PyObject *row = Py_BuildValue("(OnO)", v->run, n, removed ? Py_True : Py_False);
        if (!row || PyList_Append(touched, row) < 0) {
            Py_XDECREF(row); Py_DECREF(pages); Py_DECREF(touched); return nullptr;
        }
        Py_DECREF(row);
        if (removed) erase(o, v); else v->n -= n;
    }
    PyObject *done = PyBytes_FromStringAndSize(reinterpret_cast<const char *>(rows.data()),
                                               2 * applied * sizeof(int64_t));
    if (!done || (written != total && PyByteArray_Resize(pages, written * sizeof(int64_t)) < 0)) {
        Py_XDECREF(done); Py_DECREF(pages); Py_DECREF(touched); return nullptr;
    }
    return Py_BuildValue("(NNN)", done, pages, touched);
}

static PyObject *visited(PyObject *, PyObject *op) {
    Order *o = order_of(op); if (!o) return nullptr;
    return PyLong_FromSsize_t(o->visited);
}

static PyMethodDef methods[] = {
    {"order", new_order, METH_NOARGS, nullptr}, {"update", update, METH_VARARGS, nullptr},
    {"resize", resize, METH_VARARGS, nullptr}, {"remove", remove_node, METH_VARARGS, nullptr},
    {"value", value, METH_VARARGS, nullptr}, {"find", find, METH_VARARGS, nullptr},
    {"span", span, METH_VARARGS, nullptr}, {"map", map_pages, METH_VARARGS, nullptr}, {"lead", lead, METH_VARARGS, nullptr},
    {"prefix", source_prefix, METH_VARARGS, nullptr}, {"source_map", map_source, METH_VARARGS, nullptr},
    {"select", select_nodes, METH_VARARGS, nullptr}, {"take", take_ends, METH_VARARGS, nullptr},
    {"visited", visited, METH_O, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_tierorder", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__tierorder() { return PyModule_Create(&module); }
