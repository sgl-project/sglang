// SPDX-License-Identifier: Apache-2.0
// Adapted from Hunyuan3D-2: https://github.com/Tencent/Hunyuan3D-2
// Original license: TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;
using namespace std;

std::pair<py::array_t<float>, py::array_t<uint8_t>>
meshVerticeInpaint_smooth(py::array_t<float> texture, py::array_t<uint8_t> mask,
                          py::array_t<float> vtx_pos, py::array_t<float> vtx_uv,
                          py::array_t<int> pos_idx, py::array_t<int> uv_idx) {
  auto texture_buf = texture.request();
  auto mask_buf = mask.request();
  auto vtx_pos_buf = vtx_pos.request();
  auto vtx_uv_buf = vtx_uv.request();
  auto pos_idx_buf = pos_idx.request();
  auto uv_idx_buf = uv_idx.request();

  int texture_height = texture_buf.shape[0];
  int texture_width = texture_buf.shape[1];
  int texture_channel = texture_buf.shape[2];
  float *texture_ptr = static_cast<float *>(texture_buf.ptr);
  uint8_t *mask_ptr = static_cast<uint8_t *>(mask_buf.ptr);

  int vtx_num = vtx_pos_buf.shape[0];
  float *vtx_pos_ptr = static_cast<float *>(vtx_pos_buf.ptr);
  float *vtx_uv_ptr = static_cast<float *>(vtx_uv_buf.ptr);
  int *pos_idx_ptr = static_cast<int *>(pos_idx_buf.ptr);
  int *uv_idx_ptr = static_cast<int *>(uv_idx_buf.ptr);

  vector<float> vtx_mask(vtx_num, 0.0f);
  vector<vector<float>> vtx_color(vtx_num,
                                  vector<float>(texture_channel, 0.0f));
  vector<int> uncolored_vtxs;

  vector<vector<int>> G(vtx_num);

  for (int i = 0; i < uv_idx_buf.shape[0]; ++i) {
    for (int k = 0; k < 3; ++k) {
      int vtx_uv_idx = uv_idx_ptr[i * 3 + k];
      int vtx_idx = pos_idx_ptr[i * 3 + k];
      int uv_v = round(vtx_uv_ptr[vtx_uv_idx * 2] * (texture_width - 1));
      int uv_u =
          round((1.0 - vtx_uv_ptr[vtx_uv_idx * 2 + 1]) * (texture_height - 1));

      if (mask_ptr[uv_u * texture_width + uv_v] > 0) {
        vtx_mask[vtx_idx] = 1.0f;
        for (int c = 0; c < texture_channel; ++c) {
          vtx_color[vtx_idx][c] =
              texture_ptr[(uv_u * texture_width + uv_v) * texture_channel + c];
        }
      } else {
        uncolored_vtxs.push_back(vtx_idx);
      }

      G[pos_idx_ptr[i * 3 + k]].push_back(pos_idx_ptr[i * 3 + (k + 1) % 3]);
    }
  }

  int smooth_count = 2;
  int last_uncolored_vtx_count = 0;
  while (smooth_count > 0) {
    int uncolored_vtx_count = 0;

    for (int vtx_idx : uncolored_vtxs) {

      vector<float> sum_color(texture_channel, 0.0f);
      float total_weight = 0.0f;

      array<float, 3> vtx_0 = {vtx_pos_ptr[vtx_idx * 3],
                               vtx_pos_ptr[vtx_idx * 3 + 1],
                               vtx_pos_ptr[vtx_idx * 3 + 2]};
      for (int connected_idx : G[vtx_idx]) {
        if (vtx_mask[connected_idx] > 0) {
          array<float, 3> vtx1 = {vtx_pos_ptr[connected_idx * 3],
                                  vtx_pos_ptr[connected_idx * 3 + 1],
                                  vtx_pos_ptr[connected_idx * 3 + 2]};
          float dist_weight = 1.0f / max(sqrt(pow(vtx_0[0] - vtx1[0], 2) +
                                              pow(vtx_0[1] - vtx1[1], 2) +
                                              pow(vtx_0[2] - vtx1[2], 2)),
                                         1E-4);
          dist_weight = dist_weight * dist_weight;
          for (int c = 0; c < texture_channel; ++c) {
            sum_color[c] += vtx_color[connected_idx][c] * dist_weight;
          }
          total_weight += dist_weight;
        }
      }

      if (total_weight > 0.0f) {
        for (int c = 0; c < texture_channel; ++c) {
          vtx_color[vtx_idx][c] = sum_color[c] / total_weight;
        }
        vtx_mask[vtx_idx] = 1.0f;
      } else {
        uncolored_vtx_count++;
      }
    }

    if (last_uncolored_vtx_count == uncolored_vtx_count) {
      smooth_count--;
    } else {
      smooth_count++;
    }
    last_uncolored_vtx_count = uncolored_vtx_count;
  }

  py::array_t<float> new_texture(texture_buf.size);
  py::array_t<uint8_t> new_mask(mask_buf.size);

  auto new_texture_buf = new_texture.request();
  auto new_mask_buf = new_mask.request();

  float *new_texture_ptr = static_cast<float *>(new_texture_buf.ptr);
  uint8_t *new_mask_ptr = static_cast<uint8_t *>(new_mask_buf.ptr);
  std::copy(texture_ptr, texture_ptr + texture_buf.size, new_texture_ptr);
  std::copy(mask_ptr, mask_ptr + mask_buf.size, new_mask_ptr);

  for (int face_idx = 0; face_idx < uv_idx_buf.shape[0]; ++face_idx) {
    for (int k = 0; k < 3; ++k) {
      int vtx_uv_idx = uv_idx_ptr[face_idx * 3 + k];
      int vtx_idx = pos_idx_ptr[face_idx * 3 + k];

      if (vtx_mask[vtx_idx] == 1.0f) {
        int uv_v = round(vtx_uv_ptr[vtx_uv_idx * 2] * (texture_width - 1));
        int uv_u = round((1.0 - vtx_uv_ptr[vtx_uv_idx * 2 + 1]) *
                         (texture_height - 1));

        for (int c = 0; c < texture_channel; ++c) {
          new_texture_ptr[(uv_u * texture_width + uv_v) * texture_channel + c] =
              vtx_color[vtx_idx][c];
        }
        new_mask_ptr[uv_u * texture_width + uv_v] = 255;
      }
    }
  }

  new_texture.resize({texture_height, texture_width, 3});
  new_mask.resize({texture_height, texture_width});
  return std::make_pair(new_texture, new_mask);
}

std::pair<py::array_t<float>, py::array_t<uint8_t>>
meshVerticeInpaint(py::array_t<float> texture, py::array_t<uint8_t> mask,
                   py::array_t<float> vtx_pos, py::array_t<float> vtx_uv,
                   py::array_t<int> pos_idx, py::array_t<int> uv_idx,
                   const std::string &method = "smooth") {
  if (method == "smooth") {
    return meshVerticeInpaint_smooth(texture, mask, vtx_pos, vtx_uv, pos_idx,
                                     uv_idx);
  } else {
    throw std::invalid_argument("Invalid method. Use 'smooth'.");
  }
}

namespace {

inline int qem_num_threads() {
#ifdef _OPENMP
  int nt = omp_get_max_threads();
  return nt > 16 ? 16 : (nt < 1 ? 1 : nt);
#else
  return 1;
#endif
}

// LSD radix sort on uint64_t keys (11 bits per pass, serial path for small
// arrays).
void radix_sort_u64_serial(std::vector<uint64_t> &keys,
                           std::vector<uint64_t> &tmp, uint64_t max_key) {
  const size_t n = keys.size();
  if (n <= 1)
    return;
  if (tmp.size() < n)
    tmp.resize(n);
  constexpr int BITS = 11;
  constexpr size_t BUCKETS = size_t(1) << BITS;
  constexpr uint64_t MASK = BUCKETS - 1;
  std::array<size_t, BUCKETS> counts;

  uint64_t *src = keys.data();
  uint64_t *dst = tmp.data();
  int shift = 0;
  bool swapped = false;
  while (shift < 64 && (max_key >> shift) != 0) {
    counts.fill(0);
    for (size_t i = 0; i < n; ++i) {
      counts[(src[i] >> shift) & MASK]++;
    }
    size_t offset = 0;
    for (size_t b = 0; b < BUCKETS; ++b) {
      size_t c = counts[b];
      counts[b] = offset;
      offset += c;
    }
    for (size_t i = 0; i < n; ++i) {
      uint64_t k = src[i];
      dst[counts[(k >> shift) & MASK]++] = k;
    }
    std::swap(src, dst);
    swapped = !swapped;
    shift += BITS;
  }
  if (swapped) {
    std::copy(tmp.begin(), tmp.begin() + n, keys.begin());
  }
}

void radix_sort_u64(std::vector<uint64_t> &keys, std::vector<uint64_t> &tmp,
                    uint64_t max_key, int nthreads) {
  const size_t n = keys.size();
  if (n < 65536 || nthreads <= 1) {
    radix_sort_u64_serial(keys, tmp, max_key);
    return;
  }
#ifdef _OPENMP
  if (tmp.size() < n)
    tmp.resize(n);
  constexpr int BITS = 8;
  constexpr size_t BUCKETS = 256;
  std::vector<size_t> hist(static_cast<size_t>(nthreads) * BUCKETS);
  uint64_t *src = keys.data();
  uint64_t *dst = tmp.data();
  int shift = 0;
  bool swapped = false;
  while (shift < 64 && (max_key >> shift) != 0) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int tid = 0; tid < nthreads; ++tid) {
      size_t start =
          (n * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
      size_t end =
          (n * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
      size_t *h = &hist[static_cast<size_t>(tid) * BUCKETS];
      std::fill_n(h, BUCKETS, 0);
      for (size_t i = start; i < end; ++i) {
        h[(src[i] >> shift) & 255]++;
      }
    }
    size_t total = 0;
    for (size_t b = 0; b < BUCKETS; ++b) {
      for (int t = 0; t < nthreads; ++t) {
        size_t c = hist[static_cast<size_t>(t) * BUCKETS + b];
        hist[static_cast<size_t>(t) * BUCKETS + b] = total;
        total += c;
      }
    }
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int tid = 0; tid < nthreads; ++tid) {
      size_t start =
          (n * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
      size_t end =
          (n * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
      size_t local_off[BUCKETS];
      std::copy_n(&hist[static_cast<size_t>(tid) * BUCKETS], BUCKETS,
                  local_off);
      for (size_t i = start; i < end; ++i) {
        uint64_t k = src[i];
        dst[local_off[(k >> shift) & 255]++] = k;
      }
    }
    std::swap(src, dst);
    swapped = !swapped;
    shift += BITS;
  }
  if (swapped) {
    std::copy(tmp.begin(), tmp.begin() + n, keys.begin());
  }
#else
  radix_sort_u64_serial(keys, tmp, max_key);
#endif
}

struct FaceKey {
  int32_t a, b, c;
};

struct FaceHashTable {
  std::vector<FaceKey> slots;
  size_t mask = 0;

  void reset(size_t expected_entries) {
    size_t cap = 16;
    while (cap < expected_entries * 2)
      cap <<= 1;
    slots.assign(cap, FaceKey{-1, -1, -1});
    mask = cap - 1;
  }

  bool insert(int32_t a, int32_t b, int32_t c) {
    uint64_t h = (uint64_t(uint32_t(a)) * 0x9e3779b97f4a7c15ULL) ^
                 (uint64_t(uint32_t(b)) * 0xbf58476d1ce4e5b9ULL) ^
                 (uint64_t(uint32_t(c)) * 0x94d049bb133111ebULL);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    size_t idx = size_t(h) & mask;
    while (true) {
      const FaceKey &cur = slots[idx];
      if (cur.a == -1) {
        slots[idx] = FaceKey{a, b, c};
        return true;
      }
      if (cur.a == a && cur.b == b && cur.c == c) {
        return false;
      }
      idx = (idx + 1) & mask;
    }
  }
};

} // namespace

std::pair<py::array_t<double>, py::array_t<int64_t>> qemDecimate(
    py::array_t<double, py::array::c_style | py::array::forcecast> vertices,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> faces,
    int64_t target_faces, int max_rounds = 100) {
  auto v_buf = vertices.request();
  auto f_buf = faces.request();
  if (v_buf.ndim != 2 || v_buf.shape[1] != 3) {
    throw std::invalid_argument("vertices must have shape (V, 3)");
  }
  if (f_buf.ndim != 2 || f_buf.shape[1] != 3) {
    throw std::invalid_argument("faces must have shape (F, 3)");
  }

  size_t nv = static_cast<size_t>(v_buf.shape[0]);
  size_t nf = static_cast<size_t>(f_buf.shape[0]);
  if (nv > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    throw std::invalid_argument("qemDecimate supports up to 2^31-1 vertices");
  }

  std::vector<double> v(nv * 3);
  std::copy_n(static_cast<const double *>(v_buf.ptr), nv * 3, v.data());
  std::vector<int32_t> f(nf * 3);
  const int64_t *f_in = static_cast<const int64_t *>(f_buf.ptr);
  for (size_t i = 0; i < nf * 3; ++i) {
    if (f_in[i] < 0 || static_cast<size_t>(f_in[i]) >= nv) {
      throw std::invalid_argument("face index outside vertex array");
    }
    f[i] = static_cast<int32_t>(f_in[i]);
  }

  {
    py::gil_scoped_release release;

    const int nthreads = qem_num_threads();
    std::vector<uint64_t> edge_keys;
    std::vector<uint64_t> edge_tmp;
    std::vector<uint8_t> on_boundary;
    std::vector<int32_t> e0;
    std::vector<int32_t> e1;
    std::vector<double> Q;
    std::vector<double> normals;
    std::vector<double> opt_x;
    std::vector<double> cost;
    std::vector<uint8_t> blocked;
    std::vector<double> best;
    std::vector<int32_t> cand_idx;
    std::vector<int32_t> remap;
    std::vector<int32_t> owner;
    std::vector<double> saved_v;
    std::vector<uint8_t> bad_mark;
    std::vector<int32_t> bad_list;
    std::vector<int32_t> next_f;
    std::vector<uint8_t> used;
    std::vector<int32_t> v_remap;
    FaceHashTable dedup;

    auto compact_vertices = [&]() {
      used.assign(nv, 0);
      for (size_t i = 0; i < nf * 3; ++i) {
        used[f[i]] = 1;
      }
      v_remap.resize(nv);
      size_t new_nv = 0;
      for (size_t i = 0; i < nv; ++i) {
        if (used[i]) {
          v_remap[i] = static_cast<int32_t>(new_nv);
          if (new_nv != i) {
            v[new_nv * 3 + 0] = v[i * 3 + 0];
            v[new_nv * 3 + 1] = v[i * 3 + 1];
            v[new_nv * 3 + 2] = v[i * 3 + 2];
          }
          ++new_nv;
        } else {
          v_remap[i] = -1;
        }
      }
      if (new_nv != nv) {
        v.resize(new_nv * 3);
        for (size_t i = 0; i < nf * 3; ++i) {
          f[i] = v_remap[f[i]];
        }
        nv = new_nv;
      }
    };

    for (int round = 0; round < max_rounds; ++round) {
      if (static_cast<int64_t>(nf) <= target_faces)
        break;

      unsigned int v_bits = 1;
      while ((uint64_t(1) << v_bits) < static_cast<uint64_t>(nv)) {
        ++v_bits;
      }
      const uint64_t v_mask = (uint64_t(1) << v_bits) - 1;

      const size_t n_dir = nf * 3;
      edge_keys.resize(n_dir);
      uint64_t max_key = 0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads)                                 \
    reduction(max : max_key) if (nf > 16384 && nthreads > 1)
#endif
      for (size_t i = 0; i < nf; ++i) {
        int32_t a = f[i * 3 + 0];
        int32_t b = f[i * 3 + 1];
        int32_t c = f[i * 3 + 2];
        uint64_t k0 =
            (uint64_t(a < b ? a : b) << v_bits) | uint64_t(a < b ? b : a);
        uint64_t k1 =
            (uint64_t(b < c ? b : c) << v_bits) | uint64_t(b < c ? c : b);
        uint64_t k2 =
            (uint64_t(c < a ? c : a) << v_bits) | uint64_t(c < a ? a : c);
        edge_keys[i * 3 + 0] = k0;
        edge_keys[i * 3 + 1] = k1;
        edge_keys[i * 3 + 2] = k2;
        if (k0 > max_key)
          max_key = k0;
        if (k1 > max_key)
          max_key = k1;
        if (k2 > max_key)
          max_key = k2;
      }

      radix_sort_u64(edge_keys, edge_tmp, max_key, nthreads);

      on_boundary.assign(nv, 0);
      e0.clear();
      e1.clear();
      e0.reserve(nf * 3 / 2);
      e1.reserve(nf * 3 / 2);

      {
        size_t i = 0;
        while (i < n_dir) {
          uint64_t k = edge_keys[i];
          size_t j = i + 1;
          while (j < n_dir && edge_keys[j] == k)
            ++j;
          size_t cnt = j - i;
          if (cnt == 1) {
            on_boundary[k >> v_bits] = 1;
            on_boundary[k & v_mask] = 1;
          } else if (cnt == 2) {
            e0.push_back(static_cast<int32_t>(k >> v_bits));
            e1.push_back(static_cast<int32_t>(k & v_mask));
          }
          i = j;
        }
      }

      size_t ne = 0;
      for (size_t i = 0; i < e0.size(); ++i) {
        int32_t u = e0[i];
        int32_t w = e1[i];
        if (!on_boundary[u] && !on_boundary[w]) {
          e0[ne] = u;
          e1[ne] = w;
          ++ne;
        }
      }
      e0.resize(ne);
      e1.resize(ne);
      if (ne == 0)
        break;

      Q.assign(nv * 10, 0.0);
      normals.resize(nf * 3);
      for (size_t i = 0; i < nf; ++i) {
        int32_t i0 = f[i * 3 + 0];
        int32_t i1 = f[i * 3 + 1];
        int32_t i2 = f[i * 3 + 2];
        double p0x = v[i0 * 3 + 0], p0y = v[i0 * 3 + 1], p0z = v[i0 * 3 + 2];
        double e1x = v[i1 * 3 + 0] - p0x, e1y = v[i1 * 3 + 1] - p0y,
               e1z = v[i1 * 3 + 2] - p0z;
        double e2x = v[i2 * 3 + 0] - p0x, e2y = v[i2 * 3 + 1] - p0y,
               e2z = v[i2 * 3 + 2] - p0z;
        double nx = e1y * e2z - e1z * e2y;
        double ny = e1z * e2x - e1x * e2z;
        double nz = e1x * e2y - e1y * e2x;
        normals[i * 3 + 0] = nx;
        normals[i * 3 + 1] = ny;
        normals[i * 3 + 2] = nz;
        double nrm = std::sqrt(nx * nx + ny * ny + nz * nz);
        double inv = 1.0 / (nrm > 1e-20 ? nrm : 1e-20);
        nx *= inv;
        ny *= inv;
        nz *= inv;
        double d = -(nx * p0x + ny * p0y + nz * p0z);
        double q00 = nx * nx, q01 = nx * ny, q02 = nx * nz, q03 = nx * d;
        double q11 = ny * ny, q12 = ny * nz, q13 = ny * d;
        double q22 = nz * nz, q23 = nz * d, q33 = d * d;
        const int32_t verts[3] = {i0, i1, i2};
        for (int t = 0; t < 3; ++t) {
          double *qp = &Q[verts[t] * 10];
          qp[0] += q00;
          qp[1] += q01;
          qp[2] += q02;
          qp[3] += q03;
          qp[4] += q11;
          qp[5] += q12;
          qp[6] += q13;
          qp[7] += q22;
          qp[8] += q23;
          qp[9] += q33;
        }
      }

      opt_x.resize(ne * 3);
      cost.resize(ne);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) if (ne > 16384 && nthreads > 1)
#endif
      for (size_t i = 0; i < ne; ++i) {
        int32_t u = e0[i];
        int32_t w = e1[i];
        const double *qu = &Q[u * 10];
        const double *qw = &Q[w * 10];
        double a00 = qu[0] + qw[0], a01 = qu[1] + qw[1], a02 = qu[2] + qw[2],
               q03 = qu[3] + qw[3];
        double a11 = qu[4] + qw[4], a12 = qu[5] + qw[5], q13 = qu[6] + qw[6];
        double a22 = qu[7] + qw[7], q23 = qu[8] + qw[8], q33 = qu[9] + qw[9];

        double vux = v[u * 3 + 0], vuy = v[u * 3 + 1], vuz = v[u * 3 + 2];
        double vwx = v[w * 3 + 0], vwy = v[w * 3 + 1], vwz = v[w * 3 + 2];
        double mx = 0.5 * (vux + vwx);
        double my = 0.5 * (vuy + vwy);
        double mz = 0.5 * (vuz + vwz);
        double xx = mx, xy = my, xz = mz;

        double c00 = a11 * a22 - a12 * a12;
        double c01 = a02 * a12 - a01 * a22;
        double c02 = a01 * a12 - a02 * a11;
        double det = a00 * c00 + a01 * c01 + a02 * c02;
        if (std::abs(det) > 1e-12) {
          double c11 = a00 * a22 - a02 * a02;
          double c12 = a01 * a02 - a00 * a12;
          double c22 = a00 * a11 - a01 * a01;
          double inv_det = 1.0 / det;
          double b0 = -q03, b1 = -q13, b2 = -q23;
          double sx = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det;
          double sy = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det;
          double sz = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det;
          double dx = sx - mx, dy = sy - my, dz = sz - mz;
          double ex = vwx - vux, ey = vwy - vuy, ez = vwz - vuz;
          if (dx * dx + dy * dy + dz * dz <=
              4.0 * (ex * ex + ey * ey + ez * ez)) {
            xx = sx;
            xy = sy;
            xz = sz;
          }
        }
        opt_x[i * 3 + 0] = xx;
        opt_x[i * 3 + 1] = xy;
        opt_x[i * 3 + 2] = xz;
        double err = a00 * xx * xx + a11 * xy * xy + a22 * xz * xz + q33 +
                     2.0 * (a01 * xx * xy + a02 * xx * xz + q03 * xx +
                            a12 * xy * xz + q13 * xy + q23 * xz);
        cost[i] = err > 0.0 ? err : 0.0;
      }

      const size_t budget = static_cast<size_t>(
          std::max<int64_t>(1, (static_cast<int64_t>(nf) - target_faces) / 2));

      blocked.assign(ne, 0);
      remap.resize(nv);
      std::iota(remap.begin(), remap.end(), 0);
      owner.assign(nv, -1);

      auto check_collapse = [&](const std::vector<int32_t> &idx,
                                std::vector<int32_t> &bad_out) {
        const size_t nc = idx.size();
        saved_v.resize(nc * 3);
        for (size_t k = 0; k < nc; ++k) {
          int32_t ei = idx[k];
          int32_t u = e0[ei];
          int32_t w = e1[ei];
          saved_v[k * 3 + 0] = v[u * 3 + 0];
          saved_v[k * 3 + 1] = v[u * 3 + 1];
          saved_v[k * 3 + 2] = v[u * 3 + 2];
          v[u * 3 + 0] = opt_x[ei * 3 + 0];
          v[u * 3 + 1] = opt_x[ei * 3 + 1];
          v[u * 3 + 2] = opt_x[ei * 3 + 2];
          remap[w] = u;
          owner[u] = static_cast<int32_t>(k);
          owner[w] = static_cast<int32_t>(k);
        }
        bad_mark.assign(nc, 0);
        bad_out.clear();
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) if (nf > 16384 && nthreads > 1)
#endif
        for (size_t i = 0; i < nf; ++i) {
          int32_t a = f[i * 3 + 0];
          int32_t b = f[i * 3 + 1];
          int32_t c = f[i * 3 + 2];
          int32_t oa = owner[a], ob = owner[b], oc = owner[c];
          if (oa < 0 && ob < 0 && oc < 0)
            continue;
          int32_t ra = remap[a], rb = remap[b], rc = remap[c];
          if (ra == rb || rb == rc || ra == rc)
            continue;
          double p0x = v[ra * 3 + 0], p0y = v[ra * 3 + 1], p0z = v[ra * 3 + 2];
          double e1x = v[rb * 3 + 0] - p0x, e1y = v[rb * 3 + 1] - p0y,
                 e1z = v[rb * 3 + 2] - p0z;
          double e2x = v[rc * 3 + 0] - p0x, e2y = v[rc * 3 + 1] - p0y,
                 e2z = v[rc * 3 + 2] - p0z;
          double nnx = e1y * e2z - e1z * e2y;
          double nny = e1z * e2x - e1x * e2z;
          double nnz = e1x * e2y - e1y * e2x;
          double dot = normals[i * 3 + 0] * nnx + normals[i * 3 + 1] * nny +
                       normals[i * 3 + 2] * nnz;
          if (dot <= 0.0) {
            if (oa >= 0)
              bad_mark[oa] = 1;
            if (ob >= 0)
              bad_mark[ob] = 1;
            if (oc >= 0)
              bad_mark[oc] = 1;
          }
        }
        for (size_t k = 0; k < nc; ++k) {
          if (bad_mark[k]) {
            bad_out.push_back(static_cast<int32_t>(k));
          }
        }
        if (!bad_out.empty()) {
          for (size_t k = 0; k < nc; ++k) {
            int32_t ei = idx[k];
            int32_t u = e0[ei];
            int32_t w = e1[ei];
            v[u * 3 + 0] = saved_v[k * 3 + 0];
            v[u * 3 + 1] = saved_v[k * 3 + 1];
            v[u * 3 + 2] = saved_v[k * 3 + 2];
            remap[w] = w;
            owner[u] = -1;
            owner[w] = -1;
          }
        }
      };

      const double INF = std::numeric_limits<double>::infinity();
      cand_idx.clear();
      bad_list.clear();
      for (int attempt = 0; attempt < 8; ++attempt) {
        best.assign(nv, INF);
        for (size_t i = 0; i < ne; ++i) {
          if (blocked[i])
            continue;
          double c = cost[i];
          int32_t u = e0[i], w = e1[i];
          if (c < best[u])
            best[u] = c;
          if (c < best[w])
            best[w] = c;
        }
        cand_idx.clear();
        for (size_t i = 0; i < ne; ++i) {
          if (blocked[i])
            continue;
          double c = cost[i];
          if (std::isfinite(c) && c == best[e0[i]] && c == best[e1[i]]) {
            cand_idx.push_back(static_cast<int32_t>(i));
          }
        }
        if (cand_idx.empty())
          break;
        if (cand_idx.size() > budget) {
          std::nth_element(cand_idx.begin(), cand_idx.begin() + budget,
                           cand_idx.end(), [&](int32_t a, int32_t b) {
                             return cost[a] != cost[b] ? cost[a] < cost[b]
                                                       : a < b;
                           });
          cand_idx.resize(budget);
        }
        check_collapse(cand_idx, bad_list);
        if (bad_list.empty())
          break;
        for (int32_t bi : bad_list) {
          blocked[cand_idx[bi]] = 1;
        }
      }

      for (int prune = 0; prune < 8; ++prune) {
        if (cand_idx.empty() || bad_list.empty())
          break;
        size_t write = 0;
        for (size_t k = 0; k < cand_idx.size(); ++k) {
          if (!bad_mark[k]) {
            cand_idx[write++] = cand_idx[k];
          }
        }
        cand_idx.resize(write);
        if (!cand_idx.empty()) {
          check_collapse(cand_idx, bad_list);
        }
      }

      if (cand_idx.empty() || !bad_list.empty())
        break;

      dedup.reset(nf);
      next_f.clear();
      next_f.reserve(nf * 3);
      for (size_t i = 0; i < nf; ++i) {
        int32_t ra = remap[f[i * 3 + 0]];
        int32_t rb = remap[f[i * 3 + 1]];
        int32_t rc = remap[f[i * 3 + 2]];
        if (ra == rb || rb == rc || ra == rc)
          continue;
        int32_t sa = ra, sb = rb, sc = rc;
        if (sa > sb)
          std::swap(sa, sb);
        if (sb > sc)
          std::swap(sb, sc);
        if (sa > sb)
          std::swap(sa, sb);
        if (dedup.insert(sa, sb, sc)) {
          next_f.push_back(ra);
          next_f.push_back(rb);
          next_f.push_back(rc);
        }
      }
      f.swap(next_f);
      nf = f.size() / 3;
      compact_vertices();
    }

    compact_vertices();
  }

  py::array_t<double> out_v({static_cast<py::ssize_t>(nv), py::ssize_t(3)});
  py::array_t<int64_t> out_f({static_cast<py::ssize_t>(nf), py::ssize_t(3)});
  std::copy_n(v.data(), nv * 3, static_cast<double *>(out_v.request().ptr));
  int64_t *f_out = static_cast<int64_t *>(out_f.request().ptr);
  for (size_t i = 0; i < nf * 3; ++i) {
    f_out[i] = static_cast<int64_t>(f[i]);
  }
  return std::make_pair(out_v, out_f);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("meshVerticeInpaint", &meshVerticeInpaint,
        "Mesh-aware texture inpainting", py::arg("texture"), py::arg("mask"),
        py::arg("vtx_pos"), py::arg("vtx_uv"), py::arg("pos_idx"),
        py::arg("uv_idx"), py::arg("method") = "smooth");
  m.def("qemDecimate", &qemDecimate,
        "Quadric-error edge-collapse mesh decimation", py::arg("vertices"),
        py::arg("faces"), py::arg("target_faces"), py::arg("max_rounds") = 100);
}
