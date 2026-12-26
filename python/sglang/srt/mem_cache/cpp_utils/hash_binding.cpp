#include <Python.h>
#include <dlfcn.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace py = pybind11;

namespace {

constexpr std::size_t kDigestLen = 32;
constexpr std::size_t kHexLen = kDigestLen * 2;

// Resolve OpenSSL's EVP SHA-256 symbols from libcrypto at runtime so JIT builds
// do not require libssl-dev headers (<openssl/sha.h>) while still using
// OpenSSL's hardware-accelerated (SHA-NI / AVX2) assembly when available.
// Once initialized, handle/md are intentionally retained for process lifetime
// so thread_local ThreadLocalEvpCtx destructors never run after dlclose().
struct OpenSslSha256Api {
  using CtxNewFn = void *(*)();
  using CtxFreeFn = void (*)(void *);
  using MdFetchFn = void *(*)(void *, const char *, const char *);
  using Sha256MdFn = const void *(*)();
  using DigestInitExFn = int (*)(void *, const void *, void *);
  using DigestUpdateFn = int (*)(void *, const void *, std::size_t);
  using DigestFinalExFn = int (*)(void *, unsigned char *, unsigned int *);

  void *handle = nullptr;
  CtxNewFn ctx_new = nullptr;
  CtxFreeFn ctx_free = nullptr;
  DigestInitExFn digest_init_ex = nullptr;
  DigestUpdateFn digest_update = nullptr;
  DigestFinalExFn digest_final_ex = nullptr;
  const void *md = nullptr;
  bool ready = false;

  OpenSslSha256Api() {
    static constexpr const char *kCandidates[] = {
        "libcrypto.so.3",
        "libcrypto.so.1.1",
        "libcrypto.so",
    };
    for (const char *lib : kCandidates) {
      handle = dlopen(lib, RTLD_LAZY | RTLD_LOCAL);
      if (handle != nullptr) {
        break;
      }
    }
    if (handle == nullptr) {
      return;
    }
    ctx_new = reinterpret_cast<CtxNewFn>(dlsym(handle, "EVP_MD_CTX_new"));
    ctx_free = reinterpret_cast<CtxFreeFn>(dlsym(handle, "EVP_MD_CTX_free"));
    digest_init_ex =
        reinterpret_cast<DigestInitExFn>(dlsym(handle, "EVP_DigestInit_ex"));
    digest_update =
        reinterpret_cast<DigestUpdateFn>(dlsym(handle, "EVP_DigestUpdate"));
    digest_final_ex =
        reinterpret_cast<DigestFinalExFn>(dlsym(handle, "EVP_DigestFinal_ex"));
    if (!ctx_new || !ctx_free || !digest_init_ex || !digest_update ||
        !digest_final_ex) {
      dlclose(handle);
      handle = nullptr;
      return;
    }
    // Prefer EVP_MD_fetch on OpenSSL 3.x to avoid per-call provider lookup.
    auto md_fetch = reinterpret_cast<MdFetchFn>(dlsym(handle, "EVP_MD_fetch"));
    if (md_fetch != nullptr) {
      md = md_fetch(nullptr, "SHA2-256", nullptr);
    }
    if (md == nullptr) {
      auto sha256_fn =
          reinterpret_cast<Sha256MdFn>(dlsym(handle, "EVP_sha256"));
      if (sha256_fn != nullptr) {
        md = sha256_fn();
      }
    }
    if (md == nullptr) {
      dlclose(handle);
      handle = nullptr;
      return;
    }
    ready = true;
  }
};

const OpenSslSha256Api &get_openssl_sha256() {
  static const OpenSslSha256Api api;
  return api;
}

struct ThreadLocalEvpCtx {
  void *ctx = nullptr;
  OpenSslSha256Api::CtxFreeFn free_fn = nullptr;

  ThreadLocalEvpCtx() {
    const auto &api = get_openssl_sha256();
    if (api.ready) {
      ctx = api.ctx_new();
      free_fn = api.ctx_free;
    }
  }
  ~ThreadLocalEvpCtx() {
    if (ctx != nullptr && free_fn != nullptr) {
      free_fn(ctx);
    }
  }
};

// Pure C++ FIPS 180-4 SHA-256 fallback used only if libcrypto is unavailable.
struct FallbackSha256 {
  std::uint32_t state[8] = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };
  unsigned char buf[64]{};
  std::size_t buf_len = 0;
  std::uint64_t total_bytes = 0;

  static inline std::uint32_t rotr(std::uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
  }

  void compress(const unsigned char block[64]) {
    static constexpr std::uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
        0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
        0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
        0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
        0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
        0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
        0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<std::uint32_t>(block[i * 4]) << 24) |
             (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8) |
             static_cast<std::uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 =
          rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 =
          rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    std::uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
      const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temp2 = S0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
  }

  void update(const unsigned char *data, std::size_t len) {
    total_bytes += len;
    if (buf_len > 0) {
      const std::size_t take = std::min(len, 64 - buf_len);
      std::memcpy(buf + buf_len, data, take);
      buf_len += take;
      data += take;
      len -= take;
      if (buf_len == 64) {
        compress(buf);
        buf_len = 0;
      }
    }
    while (len >= 64) {
      compress(data);
      data += 64;
      len -= 64;
    }
    if (len > 0) {
      std::memcpy(buf, data, len);
      buf_len = len;
    }
  }

  void final(unsigned char out[kDigestLen]) {
    const std::uint64_t bit_len = total_bytes * 8u;
    buf[buf_len++] = 0x80u;
    if (buf_len > 56) {
      std::memset(buf + buf_len, 0, 64 - buf_len);
      compress(buf);
      buf_len = 0;
    }
    std::memset(buf + buf_len, 0, 56 - buf_len);
    for (int i = 0; i < 8; ++i) {
      buf[56 + i] = static_cast<unsigned char>(bit_len >> (56 - i * 8));
    }
    compress(buf);
    for (int i = 0; i < 8; ++i) {
      out[i * 4] = static_cast<unsigned char>(state[i] >> 24);
      out[i * 4 + 1] = static_cast<unsigned char>(state[i] >> 16);
      out[i * 4 + 2] = static_cast<unsigned char>(state[i] >> 8);
      out[i * 4 + 3] = static_cast<unsigned char>(state[i]);
    }
  }
};

inline std::uint32_t checked_u32(std::uint64_t value) {
  if (value > UINT32_MAX) {
    throw std::out_of_range("token id does not fit in uint32");
  }
  return static_cast<std::uint32_t>(value);
}

inline void digest_to_hex_chars(const unsigned char *digest, char *out) {
  static constexpr char kHex[] = "0123456789abcdef";
  for (std::size_t i = 0; i < kDigestLen; ++i) {
    const unsigned char byte = digest[i];
    out[i * 2] = kHex[byte >> 4];
    out[i * 2 + 1] = kHex[byte & 0x0f];
  }
}

std::string digest_to_hex_string(const unsigned char *digest) {
  std::string out(kHexLen, '\0');
  digest_to_hex_chars(digest, out.data());
  return out;
}

std::array<unsigned char, kDigestLen>
parse_prior_digest(py::object prior_digest_obj, bool *has_prior_digest) {
  std::array<unsigned char, kDigestLen> prior_digest{};
  *has_prior_digest = false;
  if (!prior_digest_obj.is_none()) {
    std::string prior = prior_digest_obj.cast<std::string>();
    if (prior.size() != kDigestLen) {
      throw std::invalid_argument("prior_digest must be exactly 32 bytes");
    }
    std::copy(prior.begin(), prior.end(), prior_digest.begin());
    *has_prior_digest = true;
  }
  return prior_digest;
}

inline void hash_page(const unsigned char *data, std::size_t len,
                      bool &has_prior_digest,
                      std::array<unsigned char, kDigestLen> &prior_digest,
                      bool wide = false) {
  const auto &ossl = get_openssl_sha256();
  if (ossl.ready) {
    thread_local ThreadLocalEvpCtx tl_ctx;
    if (tl_ctx.ctx != nullptr) {
      if (ossl.digest_init_ex(tl_ctx.ctx, ossl.md, nullptr) != 1) {
        throw std::runtime_error("OpenSSL EVP_DigestInit_ex failed");
      }
      if (has_prior_digest &&
          ossl.digest_update(tl_ctx.ctx, prior_digest.data(),
                             prior_digest.size()) != 1) {
        throw std::runtime_error("OpenSSL EVP_DigestUpdate failed");
      }
      if (wide) {
        // an odd byte count separates wide encoding from legacy u32 pages
        const unsigned char tag = 0xff;
        if (ossl.digest_update(tl_ctx.ctx, &tag, sizeof(tag)) != 1) {
          throw std::runtime_error("OpenSSL EVP_DigestUpdate failed");
        }
      }
      if (len > 0 && ossl.digest_update(tl_ctx.ctx, data, len) != 1) {
        throw std::runtime_error("OpenSSL EVP_DigestUpdate failed");
      }
      unsigned int out_len = 0;
      if (ossl.digest_final_ex(tl_ctx.ctx, prior_digest.data(), &out_len) !=
              1 ||
          out_len != kDigestLen) {
        throw std::runtime_error("OpenSSL EVP_DigestFinal_ex failed");
      }
      has_prior_digest = true;
      return;
    }
  }

  FallbackSha256 ctx;
  if (has_prior_digest) {
    ctx.update(prior_digest.data(), prior_digest.size());
  }
  if (wide) {
    // an odd byte count separates wide encoding from legacy u32 pages
    const unsigned char tag = 0xff;
    ctx.update(&tag, sizeof(tag));
  }
  if (len > 0) {
    ctx.update(data, len);
  }
  ctx.final(prior_digest.data());
  has_prior_digest = true;
}

template <typename RawToken>
bool has_wide_tokens(const RawToken *raw, std::size_t count) {
  if constexpr (sizeof(RawToken) == 4) {
    return false;
  }
  bool wide = false;
  for (std::size_t i = 0; i < count; ++i) {
    if (raw[i] > INT64_MAX) {
      throw std::out_of_range("token id must be a non-negative int64");
    }
    wide |= raw[i] > UINT32_MAX;
  }
  return wide;
}

template <typename RawToken>
void hash_wide_page(const RawToken *raw, std::size_t count, bool is_bigram,
                    bool &has_prior_digest,
                    std::array<unsigned char, kDigestLen> &prior_digest) {
  std::vector<std::uint64_t> words;
  if (is_bigram) {
    words.reserve(count * 2);
    for (std::size_t i = 0; i < count; ++i) {
      words.push_back(raw[i]);
      words.push_back(raw[i + 1]);
    }
  } else {
    words.assign(raw, raw + count);
  }
  hash_page(reinterpret_cast<const unsigned char *>(words.data()),
            words.size() * sizeof(std::uint64_t), has_prior_digest,
            prior_digest, true);
}

template <typename RawToken>
inline void fill_regular_page(const RawToken *raw, std::size_t start,
                              std::size_t count, std::uint32_t *out) {
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = checked_u32(raw[start + i]);
  }
}

template <>
inline void
fill_regular_page<std::uint32_t>(const std::uint32_t *raw, std::size_t start,
                                 std::size_t count, std::uint32_t *out) {
  std::copy(raw + start, raw + start + count, out);
}

template <>
inline void
fill_regular_page<std::uint64_t>(const std::uint64_t *raw, std::size_t start,
                                 std::size_t count, std::uint32_t *out) {
#if defined(__AVX2__)
  std::size_t i = 0;
  for (; i + 4 <= count; i += 4) {
    const __m256i v =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(raw + start + i));
    const __m256i high = _mm256_srli_epi64(v, 32);
    if (!_mm256_testz_si256(high, high)) {
      throw std::out_of_range("token id does not fit in uint32");
    }
    const __m256i low_pairs = _mm256_shuffle_epi32(v, _MM_SHUFFLE(2, 0, 2, 0));
    const __m128i lane0 = _mm256_castsi256_si128(low_pairs);
    const __m128i lane1 = _mm256_extracti128_si256(low_pairs, 1);
    _mm_storel_epi64(reinterpret_cast<__m128i *>(out + i), lane0);
    _mm_storel_epi64(reinterpret_cast<__m128i *>(out + i + 2), lane1);
  }
  for (; i < count; ++i) {
    out[i] = checked_u32(raw[start + i]);
  }
#else
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = checked_u32(raw[start + i]);
  }
#endif
}

template <typename RawToken>
inline void fill_bigram_page(const RawToken *raw, std::size_t start,
                             std::size_t count, std::uint32_t *out) {
  std::uint32_t prev = checked_u32(raw[start]);
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t next = checked_u32(raw[start + i + 1]);
    out[i * 2] = prev;
    out[i * 2 + 1] = next;
    prev = next;
  }
}

template <>
inline void
fill_bigram_page<std::uint32_t>(const std::uint32_t *raw, std::size_t start,
                                std::size_t count, std::uint32_t *out) {
  std::uint32_t prev = raw[start];
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t next = raw[start + i + 1];
    out[i * 2] = prev;
    out[i * 2 + 1] = next;
    prev = next;
  }
}

template <>
inline void
fill_bigram_page<std::uint64_t>(const std::uint64_t *raw, std::size_t start,
                                std::size_t count, std::uint32_t *out) {
  std::uint32_t prev = checked_u32(raw[start]);
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t next = checked_u32(raw[start + i + 1]);
    out[i * 2] = prev;
    out[i * 2 + 1] = next;
    prev = next;
  }
}

struct RawTokenBuffer {
  py::buffer_info info;
  std::size_t logical_len;
  bool is_bigram;
};

RawTokenBuffer get_raw_token_buffer(const py::buffer &raw_tokens,
                                    std::size_t logical_len,
                                    std::size_t unit_width, bool is_bigram) {
  py::buffer_info info = raw_tokens.request();
  if (info.ndim != 1) {
    throw std::invalid_argument("raw_tokens must be a one-dimensional buffer");
  }
  if (info.itemsize != 4 && info.itemsize != 8) {
    throw std::invalid_argument("raw_tokens itemsize must be 4 or 8 bytes");
  }
  const std::size_t need_raw_tokens =
      is_bigram && logical_len > 0 ? logical_len + 1 : logical_len * unit_width;
  if (static_cast<std::size_t>(info.size) < need_raw_tokens) {
    throw std::invalid_argument("raw_tokens is shorter than logical_len");
  }
  return RawTokenBuffer{std::move(info), logical_len, is_bigram};
}

template <typename RawToken>
void hash_pages_to_hex_blob(const RawToken *raw, std::size_t logical_len,
                            std::size_t page_size, std::size_t unit_width,
                            bool is_bigram, bool has_prior_digest,
                            std::array<unsigned char, kDigestLen> prior_digest,
                            std::string &hex_blob) {
  if (page_size == 0) {
    throw std::invalid_argument("page_size must be positive");
  }

  if (is_bigram) {
    unit_width = 2;
  }
  const bool can_hash_raw_bytes =
      std::is_same_v<RawToken, std::uint32_t> && !is_bigram;
  std::vector<std::uint32_t> page_words;
  if (!can_hash_raw_bytes) {
    page_words.resize(page_size * unit_width);
  }

  for (std::size_t start = 0, page_idx = 0; start < logical_len;
       start += page_size, ++page_idx) {
    const std::size_t page_units = std::min(page_size, logical_len - start);
    const auto *page_start = raw + (is_bigram ? start : start * unit_width);
    const std::size_t raw_count =
        is_bigram ? page_units + 1 : page_units * unit_width;
    if (has_wide_tokens(page_start, raw_count)) {
      hash_wide_page(page_start, is_bigram ? page_units : raw_count, is_bigram,
                     has_prior_digest, prior_digest);
      digest_to_hex_chars(prior_digest.data(),
                          hex_blob.data() + page_idx * kHexLen);
      continue;
    }
    const std::size_t page_bytes =
        page_units * unit_width * sizeof(std::uint32_t);
    const unsigned char *bytes = nullptr;

    if (can_hash_raw_bytes) {
      bytes = reinterpret_cast<const unsigned char *>(raw + start * unit_width);
    } else {
      if (is_bigram) {
        fill_bigram_page(raw, start, page_units, page_words.data());
      } else {
        fill_regular_page(raw, start * unit_width, page_units * unit_width,
                          page_words.data());
      }
      bytes = reinterpret_cast<const unsigned char *>(page_words.data());
    }

    hash_page(bytes, page_bytes, has_prior_digest, prior_digest);
    digest_to_hex_chars(prior_digest.data(),
                        hex_blob.data() + page_idx * kHexLen);
  }
}

template <typename RawToken>
std::string hash_all(const RawToken *raw, std::size_t logical_len,
                     std::size_t unit_width, bool is_bigram,
                     bool has_prior_digest,
                     std::array<unsigned char, kDigestLen> prior_digest) {
  if (is_bigram) {
    unit_width = 2;
  }
  const std::size_t raw_count =
      is_bigram && logical_len > 0 ? logical_len + 1 : logical_len * unit_width;
  if (has_wide_tokens(raw, raw_count)) {
    hash_wide_page(raw, is_bigram ? logical_len : raw_count, is_bigram,
                   has_prior_digest, prior_digest);
    return digest_to_hex_string(prior_digest.data());
  }
  const bool can_hash_raw_bytes =
      std::is_same_v<RawToken, std::uint32_t> && !is_bigram;
  const unsigned char *bytes = nullptr;
  std::size_t num_bytes = logical_len * unit_width * sizeof(std::uint32_t);

  std::vector<std::uint32_t> words;
  if (can_hash_raw_bytes) {
    bytes = reinterpret_cast<const unsigned char *>(raw);
  } else {
    words.resize(logical_len * unit_width);
    if (logical_len > 0) {
      if (is_bigram) {
        fill_bigram_page(raw, 0, logical_len, words.data());
      } else {
        fill_regular_page(raw, 0, logical_len * unit_width, words.data());
      }
    }
    bytes = reinterpret_cast<const unsigned char *>(words.data());
  }

  hash_page(bytes, num_bytes, has_prior_digest, prior_digest);
  return digest_to_hex_string(prior_digest.data());
}

py::object hex_blob_to_pylist(const std::string &hex_blob) {
  const std::size_t num_pages = hex_blob.size() / kHexLen;
  if (num_pages >
      static_cast<std::size_t>(std::numeric_limits<Py_ssize_t>::max())) {
    throw std::overflow_error("too many hash pages");
  }

  PyObject *raw_list = PyList_New(static_cast<Py_ssize_t>(num_pages));
  if (raw_list == nullptr) {
    throw py::error_already_set();
  }
  py::object list = py::reinterpret_steal<py::object>(raw_list);

  const char *data = hex_blob.data();
  for (std::size_t i = 0; i < num_pages; ++i) {
    PyObject *item = PyUnicode_FromStringAndSize(
        data + i * kHexLen, static_cast<Py_ssize_t>(kHexLen));
    if (item == nullptr) {
      throw py::error_already_set();
    }
    PyList_SET_ITEM(raw_list, static_cast<Py_ssize_t>(i), item);
  }
  return list;
}

std::string hash_str(const py::buffer &raw_tokens, std::size_t logical_len,
                     std::size_t unit_width, bool is_bigram,
                     py::object prior_digest_obj) {
  RawTokenBuffer buffer =
      get_raw_token_buffer(raw_tokens, logical_len, unit_width, is_bigram);
  bool has_prior_digest = false;
  auto prior_digest = parse_prior_digest(prior_digest_obj, &has_prior_digest);

  py::gil_scoped_release release;
  if (buffer.info.itemsize == 4) {
    return hash_all(static_cast<const std::uint32_t *>(buffer.info.ptr),
                    logical_len, unit_width, is_bigram, has_prior_digest,
                    prior_digest);
  }
  return hash_all(static_cast<const std::uint64_t *>(buffer.info.ptr),
                  logical_len, unit_width, is_bigram, has_prior_digest,
                  prior_digest);
}

py::object pages_hashes(const py::buffer &raw_tokens, std::size_t logical_len,
                        std::size_t page_size, std::size_t unit_width,
                        bool is_bigram, py::object prior_digest_obj) {
  RawTokenBuffer buffer =
      get_raw_token_buffer(raw_tokens, logical_len, unit_width, is_bigram);
  const std::size_t num_pages =
      page_size == 0 ? 0 : (logical_len + page_size - 1) / page_size;
  bool has_prior_digest = false;
  auto prior_digest = parse_prior_digest(prior_digest_obj, &has_prior_digest);
  std::string hex_blob(num_pages * kHexLen, '\0');

  {
    py::gil_scoped_release release;
    if (buffer.info.itemsize == 4) {
      hash_pages_to_hex_blob(
          static_cast<const std::uint32_t *>(buffer.info.ptr), logical_len,
          page_size, unit_width, is_bigram, has_prior_digest, prior_digest,
          hex_blob);
    } else {
      hash_pages_to_hex_blob(
          static_cast<const std::uint64_t *>(buffer.info.ptr), logical_len,
          page_size, unit_width, is_bigram, has_prior_digest, prior_digest,
          hex_blob);
    }
  }

  return hex_blob_to_pylist(hex_blob);
}

py::object get_hash(const py::buffer &raw_tokens, std::size_t logical_len,
                    std::size_t unit_width, bool is_bigram,
                    py::object prior_digest_obj, py::object page_size_obj) {
  if (page_size_obj.is_none()) {
    return py::cast(hash_str(raw_tokens, logical_len, unit_width, is_bigram,
                             prior_digest_obj));
  }
  return pages_hashes(raw_tokens, logical_len,
                      page_size_obj.cast<std::size_t>(), unit_width, is_bigram,
                      prior_digest_obj);
}

py::object get_media_hash(
    const py::buffer &raw_tokens, std::size_t logical_len, bool is_bigram,
    const std::vector<std::pair<std::size_t, std::string>> &boundaries,
    py::object prior_digest_obj, py::object page_size_obj) {
  auto buffer = get_raw_token_buffer(raw_tokens, logical_len, 1, is_bigram);
  const auto raw_len = logical_len + (is_bigram && logical_len > 0);
  std::size_t previous = 0;
  for (std::size_t i = 0; i < boundaries.size(); ++i) {
    const auto &[offset, digest] = boundaries[i];
    if (offset >= raw_len || (i && offset <= previous) ||
        digest.size() != kDigestLen)
      throw std::invalid_argument("invalid media identity boundary");
    previous = offset;
  }
  const bool single = page_size_obj.is_none();
  const auto page_size = single ? std::max<std::size_t>(1, logical_len)
                                : page_size_obj.cast<std::size_t>();
  if (!page_size)
    throw std::invalid_argument("page_size must be positive");
  bool has_prior = false;
  auto prior = parse_prior_digest(prior_digest_obj, &has_prior);
  const auto pages = single ? 1 : (logical_len + page_size - 1) / page_size;
  std::string hex_blob(pages * kHexLen, '\0');
  {
    py::gil_scoped_release release;
    std::vector<const std::string *> identities(raw_len, nullptr);
    std::size_t boundary = 0;
    const std::string *active = nullptr;
    for (std::size_t i = 0; i < raw_len; ++i) {
      if (boundary < boundaries.size() && boundaries[boundary].first == i)
        active = &boundaries[boundary++].second;
      identities[i] = active;
    }
    std::vector<std::uint64_t> words;
    for (std::size_t page = 0; page < pages; ++page) {
      words.clear();
      const auto start = page * page_size;
      const auto end = std::min(logical_len, start + page_size);
      bool wide = false;
      for (auto i = start; i < end; ++i) {
        for (std::size_t j = i; j <= i + is_bigram; ++j) {
          const auto token =
              buffer.info.itemsize == 4
                  ? static_cast<const std::uint32_t *>(buffer.info.ptr)[j]
                  : static_cast<const std::uint64_t *>(buffer.info.ptr)[j];
          if (token > INT64_MAX)
            throw std::out_of_range("token id must be a non-negative int64");
          words.push_back(token);
          wide |= token > UINT32_MAX;
          if (identities[j]) {
            wide = true;
            // the marker is outside the non-negative int64 token domain
            words.push_back(UINT64_MAX);
            std::array<std::uint64_t, 4> digest;
            std::memcpy(digest.data(), identities[j]->data(), kDigestLen);
            words.insert(words.end(), digest.begin(), digest.end());
          }
        }
      }
      if (wide) {
        hash_page(reinterpret_cast<const unsigned char *>(words.data()),
                  words.size() * 8, has_prior, prior, true);
      } else {
        std::vector<std::uint32_t> narrow(words.begin(), words.end());
        hash_page(reinterpret_cast<const unsigned char *>(narrow.data()),
                  narrow.size() * 4, has_prior, prior);
      }
      digest_to_hex_chars(prior.data(), hex_blob.data() + page * kHexLen);
    }
  }
  return single ? py::cast(hex_blob) : hex_blob_to_pylist(hex_blob);
}

std::string fallback_sha256_hex(const py::sequence &chunks) {
  FallbackSha256 ctx;
  for (py::handle item : chunks) {
    std::string chunk = item.cast<py::bytes>();
    if (!chunk.empty()) {
      ctx.update(reinterpret_cast<const unsigned char *>(chunk.data()),
                 chunk.size());
    }
  }
  unsigned char digest[kDigestLen];
  ctx.final(digest);
  return digest_to_hex_string(digest);
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("get_media_hash", &get_media_hash, py::arg("raw_tokens"),
        py::arg("logical_len"), py::arg("is_bigram"), py::arg("boundaries"),
        py::arg("prior_digest"), py::arg("page_size"));
  m.def("get_hash", &get_hash, py::arg("raw_tokens"), py::arg("logical_len"),
        py::arg("unit_width"), py::arg("is_bigram"), py::arg("prior_digest"),
        py::arg("page_size") = py::none());
  m.def("_fallback_sha256_hex", &fallback_sha256_hex, py::arg("chunks"));
}
