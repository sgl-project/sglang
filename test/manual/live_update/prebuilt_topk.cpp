// Test-only ABI for one precompiled sgl-kernel translation unit. No global
// dispatcher registrations: two versions can coexist in the same process.
#include <torch/csrc/autograd/python_variable.h>

void topk_softmax(at::Tensor &, at::Tensor &, at::Tensor &, bool, double,
                  const c10::optional<at::Tensor> &);

// Called via ctypes.PyDLL with the GIL held. Borrow tensors for this call only.
extern "C" __attribute__((visibility("default"))) void
live_topk_v1(PyObject *logits, PyObject *weights, PyObject *indices,
             int renormalize) {
  try {
    TORCH_CHECK(THPVariable_Check(logits) && THPVariable_Check(weights) &&
                THPVariable_Check(indices));
    auto x = THPVariable_Unpack(logits);
    auto w = THPVariable_Unpack(weights);
    auto ids = THPVariable_Unpack(indices);
    TORCH_CHECK(x.is_cuda() && w.device() == x.device() &&
                ids.device() == x.device());
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && ids.is_contiguous());
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 512 && x.size(0) > 0);
    TORCH_CHECK(w.dim() == 2 && w.size(1) > 0 && w.size(1) <= 10);
    TORCH_CHECK(w.scalar_type() == at::kFloat && ids.scalar_type() == at::kInt);
    topk_softmax(w, ids, x, renormalize != 0, 0.0, c10::nullopt);
  } catch (const std::exception &e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
  }
}
