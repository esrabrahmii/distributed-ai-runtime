// airt/kv_store.h — file-system backed tensor cache.
//
// Each entry lives at  <root>/<sanitized_key>.airt
// Keys must match  [A-Za-z0-9_./-]+  (slashes are converted to '__' for the
// filename so we stay flat — no nested directories).
//
// Operations: put / get / contains / remove / keys / size.
// Used by workers to (a) checkpoint a graph's input bindings and (b) cache
// hot weights so multiple worker processes can share them.
#pragma once

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "airt/io.h"
#include "airt/tensor.h"

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define AIRT_HAVE_MMAP 1
#else
#define AIRT_HAVE_MMAP 0
#endif

namespace airt {

class KvStore {
public:
    explicit KvStore(std::filesystem::path root) : root_(std::move(root)) {
        std::filesystem::create_directories(root_);
    }

    void put(std::string_view key, const Tensor<float>& t) {
        validate_key_(key);
        io::save_tensor(t, path_for_(key));
    }

    [[nodiscard]] Tensor<float> get(std::string_view key) const {
        validate_key_(key);
        auto p = path_for_(key);
        if (!std::filesystem::exists(p)) {
            throw std::out_of_range("KvStore: key not found: " + std::string(key));
        }
        return io::load_tensor(p);
    }

    [[nodiscard]] bool contains(std::string_view key) const {
        validate_key_(key);
        return std::filesystem::exists(path_for_(key));
    }

    void remove(std::string_view key) {
        validate_key_(key);
        std::filesystem::remove(path_for_(key));
    }

    [[nodiscard]] std::vector<std::string> keys() const {
        std::vector<std::string> out;
        if (!std::filesystem::exists(root_)) return out;
        for (const auto& entry : std::filesystem::directory_iterator(root_)) {
            if (entry.path().extension() != ".airt") continue;
            std::string stem = entry.path().stem().string();
            // restore slashes from the '__' encoding
            std::string key;
            key.reserve(stem.size());
            for (size_t i = 0; i < stem.size(); ++i) {
                if (i + 1 < stem.size() && stem[i] == '_' && stem[i + 1] == '_') {
                    key.push_back('/');
                    ++i;
                } else {
                    key.push_back(stem[i]);
                }
            }
            out.push_back(std::move(key));
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    [[nodiscard]] size_t size() const { return keys().size(); }

    [[nodiscard]] const std::filesystem::path& root() const noexcept { return root_; }

#if AIRT_HAVE_MMAP
    /// Read-only mapped view of an entry. The header is parsed but the data
    /// payload is mmap'd — the kernel only pages in what's touched. Lifetime
    /// of the returned `MappedTensor` keeps the mapping alive.
    class MappedTensor {
    public:
        MappedTensor() = default;
        MappedTensor(const MappedTensor&) = delete;
        MappedTensor& operator=(const MappedTensor&) = delete;
        MappedTensor(MappedTensor&& other) noexcept { *this = std::move(other); }
        MappedTensor& operator=(MappedTensor&& other) noexcept {
            if (this != &other) {
                close_();
                shape_ = std::move(other.shape_);
                data_ = other.data_;
                map_ = other.map_;
                map_size_ = other.map_size_;
                fd_ = other.fd_;
                other.data_ = nullptr;
                other.map_ = nullptr;
                other.map_size_ = 0;
                other.fd_ = -1;
            }
            return *this;
        }
        ~MappedTensor() { close_(); }

        [[nodiscard]] const Shape& shape() const noexcept { return shape_; }
        [[nodiscard]] const float* data() const noexcept { return data_; }
        [[nodiscard]] size_t size() const noexcept { return shape_.numel(); }

        /// Materialize a fully-owned Tensor by copying out of the mapping.
        [[nodiscard]] Tensor<float> to_tensor() const {
            Tensor<float> t(shape_);
            std::memcpy(t.data(), data_, size() * sizeof(float));
            return t;
        }

    private:
        friend class KvStore;
        Shape shape_;
        const float* data_ = nullptr;
        void* map_ = nullptr;
        size_t map_size_ = 0;
        int fd_ = -1;

        void close_() {
            if (map_ && map_size_) ::munmap(map_, map_size_);
            if (fd_ >= 0) ::close(fd_);
            map_ = nullptr;
            map_size_ = 0;
            fd_ = -1;
            data_ = nullptr;
        }
    };

    [[nodiscard]] MappedTensor get_mapped(std::string_view key) const {
        validate_key_(key);
        auto path = path_for_(key);
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::out_of_range("KvStore: key not found: " + std::string(key));

        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            throw std::runtime_error("KvStore: fstat failed");
        }
        const size_t map_size = static_cast<size_t>(st.st_size);
        void* map = ::mmap(nullptr, map_size, PROT_READ, MAP_SHARED, fd, 0);
        if (map == MAP_FAILED) {
            ::close(fd);
            throw std::runtime_error("KvStore: mmap failed");
        }

        // parse header
        const auto* hdr = static_cast<const uint32_t*>(map);
        if (hdr[0] != io::MAGIC) {
            ::munmap(map, map_size);
            ::close(fd);
            throw std::runtime_error("KvStore: bad magic in " + path.string());
        }
        const uint32_t ndim = hdr[3];
        const uint32_t data_off = hdr[4];
        const auto* dims_ptr =
            reinterpret_cast<const uint64_t*>(static_cast<const char*>(map) + 20);
        std::vector<size_t> dims(ndim);
        for (uint32_t i = 0; i < ndim; ++i) dims[i] = static_cast<size_t>(dims_ptr[i]);

        MappedTensor mt;
        mt.shape_ = Shape(std::move(dims));
        mt.data_ = reinterpret_cast<const float*>(static_cast<const char*>(map) + data_off);
        mt.map_ = map;
        mt.map_size_ = map_size;
        mt.fd_ = fd;
        return mt;
    }
#endif  // AIRT_HAVE_MMAP

private:
    std::filesystem::path root_;

    static void validate_key_(std::string_view key) {
        if (key.empty()) throw std::invalid_argument("KvStore: empty key");
        for (char c : key) {
            const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                            (c >= '0' && c <= '9') || c == '_' || c == '.' ||
                            c == '-' || c == '/';
            if (!ok) {
                throw std::invalid_argument(
                    "KvStore: invalid key (allowed chars: [A-Za-z0-9_./-])");
            }
        }
    }

    [[nodiscard]] std::filesystem::path path_for_(std::string_view key) const {
        std::string fname;
        fname.reserve(key.size() + 8);
        for (char c : key) {
            if (c == '/') {
                fname += "__";
            } else {
                fname.push_back(c);
            }
        }
        fname += ".airt";
        return root_ / fname;
    }
};

}  // namespace airt
