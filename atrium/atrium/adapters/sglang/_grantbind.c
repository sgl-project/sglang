/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

/* One batch call replaces pending-byte construction and the per-request callback enqueue loop. The caller
 * holds the interpreter lock, as the parent dictionary operations do; no lock is acquired and no wait occurs.
 * Prepared is the retained seven-field native grant bundle; keep[3] holds its slot address. Sources were built
 * by the pool. Pending picks follow jobs insertion order (LinkerCore._reads). */
static PyObject *arr_name, *offset_name;

static PyObject *bind_batch(PyObject *self, PyObject *args) {
    PyObject *pending, *jobs, *keys, *plans, *refs, *ring, *short_plan;
    long long base;
    if (!PyArg_ParseTuple(args, "OOOOOOLO", &pending, &jobs, &keys, &plans, &refs, &ring, &base, &short_plan))
        return NULL;
    Py_ssize_t n = PyDict_Size(jobs);
    PyObject *box = PyByteArray_FromStringAndSize(NULL, (n + 2) * 6 * sizeof(int64_t));
    PyObject *bundles = PyList_New(0), *late = PyList_New(0);
    if (!box || !bundles || !late) goto fail;
    int64_t *rows = (int64_t *)PyByteArray_AS_STRING(box);
    memset(rows, 0, (n + 2) * 6 * sizeof(int64_t));
    rows[0] = n, rows[3] = -1;
    Py_ssize_t pos = 0, j = 0, k = -1, npending = PyList_GET_SIZE(pending);
    PyObject *rid, *job;
    while (j < npending && PyDict_Next(jobs, &pos, &rid, &job)) {
        ++k;
        PyObject *entry = PyList_GET_ITEM(pending, j);
        if (PyTuple_GET_ITEM(entry, 0) != rid) continue;
        ++j;
        PyObject *ref = PyTuple_GET_ITEM(entry, 1);
        int64_t *row = rows + 6 * (k + 1);
        PyObject *p = PyDict_GetItemWithError(plans, ref);
        if (!p) {
            if (PyErr_Occurred() || PyList_Append(late, entry)) goto fail;
            PyObject *index = PyLong_FromSsize_t(k);
            if (!index) goto fail;
            int error = PyDict_SetItem(keys, rid, index);
            Py_DECREF(index);
            if (error) goto fail;
            row[0] = 1;
            continue;
        }
        if (p == Py_None) p = short_plan;
        PyObject *ids = PyTuple_GET_ITEM(job, 3), *arr = PyObject_GetAttr(ids, arr_name);
        PyObject *a = PyObject_GetAttr(ids, offset_name);
        if (!arr || !a) { Py_XDECREF(arr); Py_XDECREF(a); goto fail; }
        int64_t address = base + 8 * PyLong_AsLongLong(a);
        if (arr != ring) {
            Py_buffer view;
            if (PyObject_GetBuffer(arr, &view, PyBUF_SIMPLE)) { Py_DECREF(arr); Py_DECREF(a); goto fail; }
            address += (int64_t)view.buf - base;
            PyBuffer_Release(&view);
        }
        Py_DECREF(arr); Py_DECREF(a);
        row[0] = 7, row[1] = PyLong_AsLongLong(PyTuple_GET_ITEM(PyTuple_GET_ITEM(p, 4), 3)), row[2] = address;
        row[3] = PyLong_AsLongLong(PyTuple_GET_ITEM(job, 1));
        row[4] = PyLong_AsLongLong(PyTuple_GET_ITEM(job, 2));
        if (PyErr_Occurred() || PyList_Append(bundles, p)) goto fail;
        if (PyDict_DelItem(plans, ref) || PySet_Discard(refs, ref) < 0) goto fail;
    }
    rows[(n + 1) * 6 + 1] = PyList_GET_SIZE(late) != 0;
    return Py_BuildValue("NNN", box, bundles, late);
fail:
    Py_XDECREF(box); Py_XDECREF(bundles); Py_XDECREF(late);
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid prepared pick batch");
    return NULL;
}

static PyMethodDef methods[] = {{"bind", bind_batch, METH_VARARGS, "Bind already prepared grants in one batch."},
                               {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_grantbind", NULL, -1, methods};
PyMODINIT_FUNC PyInit__grantbind(void) {
    arr_name = PyUnicode_InternFromString("arr"), offset_name = PyUnicode_InternFromString("a");
    if (!arr_name || !offset_name) return NULL;
    return PyModule_Create(&module);
}
