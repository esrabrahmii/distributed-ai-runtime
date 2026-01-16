// airt/rpc/socket.h — RAII POSIX socket + send/recv helpers.
#pragma once

#include <arpa/inet.h>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <netinet/in.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <utility>

namespace airt::rpc {

class Socket {
public:
    Socket() = default;
    explicit Socket(int fd) noexcept : fd_(fd) {}
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    Socket(Socket&& o) noexcept : fd_(o.fd_) { o.fd_ = -1; }
    Socket& operator=(Socket&& o) noexcept {
        if (this != &o) {
            close();
            fd_ = o.fd_;
            o.fd_ = -1;
        }
        return *this;
    }
    ~Socket() { close(); }

    [[nodiscard]] int fd() const noexcept { return fd_; }
    [[nodiscard]] bool valid() const noexcept { return fd_ >= 0; }

    void close() noexcept {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }
    [[nodiscard]] int release() noexcept {
        int r = fd_;
        fd_ = -1;
        return r;
    }

private:
    int fd_ = -1;
};

inline void send_all(int fd, const void* buf, size_t n) {
    const char* p = static_cast<const char*>(buf);
    while (n > 0) {
        ssize_t s = ::send(fd, p, n, 0);
        if (s < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("airt::rpc::send_all: " + std::string(std::strerror(errno)));
        }
        p += s;
        n -= static_cast<size_t>(s);
    }
}

inline void recv_all(int fd, void* buf, size_t n) {
    char* p = static_cast<char*>(buf);
    while (n > 0) {
        ssize_t r = ::recv(fd, p, n, 0);
        if (r == 0) throw std::runtime_error("airt::rpc::recv_all: connection closed");
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("airt::rpc::recv_all: " + std::string(std::strerror(errno)));
        }
        p += r;
        n -= static_cast<size_t>(r);
    }
}

inline Socket connect_tcp(const std::string& host, uint16_t port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("airt::rpc::connect_tcp: socket() failed");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
        ::close(fd);
        throw std::runtime_error("airt::rpc::connect_tcp: invalid host: " + host);
    }
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error("airt::rpc::connect_tcp(" + host + ":" +
                                 std::to_string(port) + "): " + std::strerror(err));
    }
    return Socket(fd);
}

inline Socket listen_tcp(uint16_t port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("airt::rpc::listen_tcp: socket() failed");
    int yes = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = INADDR_ANY;
    if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        throw std::runtime_error("airt::rpc::listen_tcp: bind() failed: " +
                                 std::string(std::strerror(errno)));
    }
    if (::listen(fd, 16) < 0) {
        ::close(fd);
        throw std::runtime_error("airt::rpc::listen_tcp: listen() failed");
    }
    return Socket(fd);
}

}  // namespace airt::rpc
