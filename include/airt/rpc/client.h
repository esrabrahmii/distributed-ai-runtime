// airt/rpc/client.h — coordinator-side client. Wraps a TCP connection,
// exposes one method per RPC.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "airt/io.h"
#include "airt/rpc/dispatcher.h"
#include "airt/rpc/socket.h"
#include "airt/rpc/wire.h"
#include "airt/tensor.h"

namespace airt::rpc {

class Client {
public:
    Client(std::string host, uint16_t port)
        : host_(std::move(host)), port_(port) {
        sock_ = connect_tcp(host_, port_);
    }

    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;
    Client(Client&&) noexcept = default;
    Client& operator=(Client&&) noexcept = default;

    ~Client() {
        if (sock_.valid()) {
            try {
                send_frame(sock_.fd(), MsgType::Bye, {});
            } catch (...) {}
        }
    }

    [[nodiscard]] std::string ping() {
        send_frame(sock_.fd(), MsgType::PingReq, {});
        auto f = recv_frame(sock_.fd());
        if (f.type != MsgType::PingRes) {
            throw std::runtime_error("Client::ping: unexpected response");
        }
        if (f.payload.size() < 4) return "";
        uint32_t info_len = 0;
        std::memcpy(&info_len, f.payload.data(), 4);
        return std::string(f.payload.data() + 4, info_len);
    }

    [[nodiscard]] Tensor<float> execute(
        const std::string& op_name, const std::vector<const Tensor<float>*>& inputs) {
        auto payload = encode_exec_req(op_name, inputs);
        send_frame(sock_.fd(), MsgType::ExecReq, payload);

        auto f = recv_frame(sock_.fd());
        if (f.type == MsgType::ExecErr) {
            uint32_t mlen = 0;
            std::memcpy(&mlen, f.payload.data(), 4);
            throw std::runtime_error(
                "remote: " + std::string(f.payload.data() + 4, mlen));
        }
        if (f.type != MsgType::ExecRes) {
            throw std::runtime_error("Client::execute: unexpected response");
        }
        return io::deserialize_tensor(f.payload.data(), f.payload.size());
    }

    [[nodiscard]] const std::string& host() const noexcept { return host_; }
    [[nodiscard]] uint16_t port() const noexcept { return port_; }

private:
    std::string host_;
    uint16_t port_;
    Socket sock_;
};

}  // namespace airt::rpc
