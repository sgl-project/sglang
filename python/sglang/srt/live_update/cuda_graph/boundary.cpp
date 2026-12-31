// Host-only fast path. Copy the borrowed dependency list before the next
// launch; neither a CUDA context nor a tensor is owned by this extension.
#include <Python.h>
#include <cuda.h>

namespace {
PyObject *error(CUresult status) {
  return PyErr_Format(PyExc_RuntimeError, "operator capture: CUDA error %d",
                      static_cast<int>(status));
}

PyObject *boundary(PyObject *, PyObject *arg) {
  auto stream = static_cast<CUstream>(PyLong_AsVoidPtr(arg));
  if (PyErr_Occurred())
    return nullptr;
  CUstreamCaptureStatus status;
  CUgraph graph;
  const CUgraphNode *deps;
  size_t n, count;
  const CUgraphEdgeData *edges;
  auto rc = cuStreamGetCaptureInfo_v3(stream, &status, nullptr, &graph, &deps,
                                      &edges, &n);
  if (rc != CUDA_SUCCESS)
    return error(rc);
  if (status != CU_STREAM_CAPTURE_STATUS_ACTIVE)
    Py_RETURN_NONE;
  rc = cuGraphGetNodes(graph, nullptr, &count);
  if (rc != CUDA_SUCCESS)
    return error(rc);
  PyObject *prior = PyTuple_New(n);
  if (!prior)
    return nullptr;
  for (size_t i = 0; i < n; ++i) {
    PyObject *node = PyLong_FromVoidPtr(deps[i]);
    if (!node) {
      Py_DECREF(prior);
      return nullptr;
    }
    PyTuple_SET_ITEM(prior, i, node);
  }
  return Py_BuildValue("NnN", PyLong_FromVoidPtr(graph),
                       static_cast<Py_ssize_t>(count), prior);
}

// Wrap the clone in the driver's CUgraph type for the normal registry
// ownership path. The borrowed raw graph needs no Python wrapper.
PyObject *clone_graph(PyObject *, PyObject *args) {
  PyObject *source, *wrap;
  if (!PyArg_UnpackTuple(args, "clone_graph", 2, 2, &source, &wrap))
    return nullptr;
  auto graph = static_cast<CUgraph>(PyLong_AsVoidPtr(source));
  if (PyErr_Occurred())
    return nullptr;
  CUgraph copy;
  auto rc = cuGraphClone(&copy, graph);
  if (rc != CUDA_SUCCESS)
    return error(rc);
  PyObject *handle = PyLong_FromVoidPtr(copy);
  PyObject *result = handle ? PyObject_CallOneArg(wrap, handle) : nullptr;
  Py_XDECREF(handle);
  if (!result)
    cuGraphDestroy(copy);
  return result;
}

PyObject *clone_node(PyObject *, PyObject *args) {
  PyObject *source, *target;
  if (!PyArg_UnpackTuple(args, "clone_node", 2, 2, &source, &target))
    return nullptr;
  auto node = static_cast<CUgraphNode>(PyLong_AsVoidPtr(source));
  if (PyErr_Occurred())
    return nullptr;
  auto graph = static_cast<CUgraph>(PyLong_AsVoidPtr(target));
  if (PyErr_Occurred())
    return nullptr;
  CUgraphNode copy;
  auto rc = cuGraphNodeFindInClone(&copy, node, graph);
  if (rc != CUDA_SUCCESS)
    return error(rc);
  return PyLong_FromVoidPtr(copy);
}

// A combined observer sees *every* PY_START, including all of torch and
// Triton. Only enter Python for package code or an explicitly enrolled
// launcher (which may live outside the package). Keep selection, thread
// ownership and frame handling in the original Python callback.
PyObject *dispatch(PyObject *config, PyObject *const *args, Py_ssize_t n) {
  if (n != 2 || !PyCode_Check(args[0]))
    return PyErr_Format(PyExc_TypeError, "expected PY_START(code, offset)");
  auto *code = reinterpret_cast<PyCodeObject *>(args[0]);
  PyObject *roots = PyTuple_GET_ITEM(config, 0);
  PyObject *enrolled = PyTuple_GET_ITEM(config, 1);
  PyObject *start = PyTuple_GET_ITEM(config, 2);
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(enrolled); ++i) {
    if (args[0] == PyTuple_GET_ITEM(enrolled, i))
      return PyObject_Vectorcall(start, args, n, nullptr);
  }
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(roots); ++i) {
    auto match = PyUnicode_Tailmatch(
        code->co_filename, PyTuple_GET_ITEM(roots, i), 0, PY_SSIZE_T_MAX, -1);
    if (match < 0)
      return nullptr;
    if (match)
      return PyObject_Vectorcall(start, args, n, nullptr);
  }
  Py_RETURN_NONE;
}

PyMethodDef start_method = {"start", reinterpret_cast<PyCFunction>(dispatch),
                            METH_FASTCALL, nullptr};
PyObject *make_start(PyObject *, PyObject *args) {
  PyObject *roots, *enrolled, *start;
  if (!PyArg_ParseTuple(args, "O!O!O", &PyTuple_Type, &roots, &PyTuple_Type,
                        &enrolled, &start))
    return nullptr;
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(roots); ++i)
    if (!PyUnicode_Check(PyTuple_GET_ITEM(roots, i)))
      return PyErr_Format(PyExc_TypeError, "invalid capture root");
  return PyCFunction_New(&start_method, args);
}

PyMethodDef methods[] = {{"boundary", boundary, METH_O, nullptr},
                         {"make_start", make_start, METH_VARARGS, nullptr},
                         {"clone_graph", clone_graph, METH_VARARGS, nullptr},
                         {"clone_node", clone_node, METH_VARARGS, nullptr},
                         {nullptr, nullptr, 0, nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_sgl_boundary", nullptr, -1,
                      methods};
} // namespace

PyMODINIT_FUNC PyInit__sgl_boundary() { return PyModule_Create(&module); }
