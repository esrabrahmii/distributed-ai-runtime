// airt/io.h — binary on-disk tensor format.
//
// File layout (little-endian, naturally aligned for mmap):
//
//   offset  size       field
//   ──────  ─────────  ────────────────────────────────────────
//   0       4          magic    "AIRT" (ASCII)
//   4       4          version  uint32 (= 1)
//   8       4          dtype    uint32 (0=float32)
//   12      4          ndim     uint32
//   16      4          data_off uint32  — byte offset to the data block
//                                         (aligned to 64 bytes)
//   20      8*ndim     dims     uint64[ndim]
//   …       padding to data_off
//   data_off …         payload  ndim·dim_i floats
//
// Why pad to 64 bytes: cache-line aligned, mmap-friendly, lets workers
// later use the mapped pages directly with SIMD intrinsics.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "airt/tensor.h"

namespace airt::io {

inline constexpr uint32_t MAGIC = 0x54524941u;     // 'A','I','R','T' little-endian
inline constexpr uint32_t VERSION = 1u;
inline constexpr uint32_t DTYPE_FLOAT32 = 0u;
inline constexpr uint32_t HEADER_ALIGN = 64u;

namespace detail {

[[nodiscard]] inline uint32_t round_up_(uint32_t v, uint32_t a) {
    return (v + a - 1u) / a * a;
}

// header size = 20 fixed bytes + 8*ndim — round up to HEADER_ALIGN
[[nodiscard]] inline uint32_t data_offset_for_(uint32_t ndim) {
    return round_up_(20u + 8u * ndim, HEADER_ALIGN);
}

}  // namespace detail

inline void save_tensor(const Tensor<float>& t, const std::filesystem::path& path) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("airt::io::save_tensor: cannot open " + path.string());

    const auto& dims = t.shape().dims();
    const uint32_t ndim = static_cast<uint32_t>(dims.size());
    const uint32_t data_off = detail::data_offset_for_(ndim);

    f.write(reinterpret_cast<const char*>(&MAGIC), 4);
    f.write(reinterpret_cast<const char*>(&VERSION), 4);
    f.write(reinterpret_cast<const char*>(&DTYPE_FLOAT32), 4);
    f.write(reinterpret_cast<const char*>(&ndim), 4);
    f.write(reinterpret_cast<const char*>(&data_off), 4);
    for (size_t d : dims) {
        uint64_t d64 = d;
        f.write(reinterpret_cast<const char*>(&d64), 8);
    }
    // pad to data_off
    const uint32_t header_so_far = 20u + 8u * ndim;
    if (data_off > header_so_far) {
        std::vector<char> pad(data_off - header_so_far, 0);
        f.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    }
    // payload
    f.write(reinterpret_cast<const char*>(t.data()),
            static_cast<std::streamsize>(t.size() * sizeof(float)));
    if (!f.good()) throw std::runtime_error("airt::io::save_tensor: write error");
}

/// Serialize a tensor to a contiguous byte buffer (same on-disk format).
[[nodiscard]] inline std::vector<char> serialize_tensor(const Tensor<float>& t) {
    const auto& dims = t.shape().dims();
    const uint32_t ndim = static_cast<uint32_t>(dims.size());
    const uint32_t data_off = detail::data_offset_for_(ndim);
    const size_t total = data_off + t.size() * sizeof(float);
    std::vector<char> buf(total, 0);
    char* p = buf.data();
    std::memcpy(p + 0, &MAGIC, 4);
    std::memcpy(p + 4, &VERSION, 4);
    std::memcpy(p + 8, &DTYPE_FLOAT32, 4);
    std::memcpy(p + 12, &ndim, 4);
    std::memcpy(p + 16, &data_off, 4);
    for (uint32_t i = 0; i < ndim; ++i) {
        uint64_t d = dims[i];
        std::memcpy(p + 20 + 8 * i, &d, 8);
    }
    std::memcpy(p + data_off, t.data(), t.size() * sizeof(float));
    return buf;
}

[[nodiscard]] inline Tensor<float> deserialize_tensor(const char* buf, size_t n) {
    if (n < HEADER_ALIGN) throw std::runtime_error("airt::io::deserialize: buffer too small");
    uint32_t magic = 0, version = 0, dtype = 0, ndim = 0, data_off = 0;
    std::memcpy(&magic, buf + 0, 4);
    std::memcpy(&version, buf + 4, 4);
    std::memcpy(&dtype, buf + 8, 4);
    std::memcpy(&ndim, buf + 12, 4);
    std::memcpy(&data_off, buf + 16, 4);
    if (magic != MAGIC) throw std::runtime_error("airt::io::deserialize: bad magic");
    if (version != VERSION) throw std::runtime_error("airt::io::deserialize: bad version");
    if (dtype != DTYPE_FLOAT32) throw std::runtime_error("airt::io::deserialize: bad dtype");

    std::vector<size_t> dims(ndim);
    for (uint32_t i = 0; i < ndim; ++i) {
        uint64_t d = 0;
        std::memcpy(&d, buf + 20 + 8 * i, 8);
        dims[i] = static_cast<size_t>(d);
    }
    Tensor<float> out(Shape(std::move(dims)));
    if (data_off + out.size() * sizeof(float) > n) {
        throw std::runtime_error("airt::io::deserialize: payload truncated");
    }
    std::memcpy(out.data(), buf + data_off, out.size() * sizeof(float));
    return out;
}

[[nodiscard]] inline Tensor<float> load_tensor(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("airt::io::load_tensor: cannot open " + path.string());

    uint32_t magic = 0, version = 0, dtype = 0, ndim = 0, data_off = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&version), 4);
    f.read(reinterpret_cast<char*>(&dtype), 4);
    f.read(reinterpret_cast<char*>(&ndim), 4);
    f.read(reinterpret_cast<char*>(&data_off), 4);

    if (magic != MAGIC) throw std::runtime_error("airt::io::load_tensor: bad magic in " + path.string());
    if (version != VERSION) throw std::runtime_error("airt::io::load_tensor: unsupported version");
    if (dtype != DTYPE_FLOAT32) throw std::runtime_error("airt::io::load_tensor: unsupported dtype");

    std::vector<size_t> dims(ndim);
    for (uint32_t i = 0; i < ndim; ++i) {
        uint64_t d = 0;
        f.read(reinterpret_cast<char*>(&d), 8);
        dims[i] = static_cast<size_t>(d);
    }

    f.seekg(data_off, std::ios::beg);
    Tensor<float> out(Shape(std::move(dims)));
    f.read(reinterpret_cast<char*>(out.data()),
           static_cast<std::streamsize>(out.size() * sizeof(float)));
    if (f.gcount() != static_cast<std::streamsize>(out.size() * sizeof(float))) {
        throw std::runtime_error("airt::io::load_tensor: short read on " + path.string());
    }
    return out;
}

}  // namespace airt::io
