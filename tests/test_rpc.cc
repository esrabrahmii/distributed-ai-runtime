// In-process RPC test: spin up a tiny server thread, connect, exchange frames.
#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <thread>
#include "airt/io.h"
#include "airt/rpc/client.h"
#include "airt/rpc/dispatcher.h"
#include "airt/rpc/socket.h"
#include "airt/rpc/wire.h"

using airt::Tensor;

TEST(RpcWire, EncodeDecodeExecReqRoundTrip) {
    Tensor<float> a({2, 2}, {1, 2, 3, 4});
    Tensor<float> b({2, 2}, {10, 20, 30, 40});
    auto buf = airt::rpc::encode_exec_req("add", {&a, &b});
    auto req = airt::rpc::decode_exec_req(buf);
    EXPECT_EQ(req.op_name, "add");
    ASSERT_EQ(req.inputs.size(), 2u);
    EXPECT_TRUE(a.equals(req.inputs[0]));
    EXPECT_TRUE(b.equals(req.inputs[1]));
}

TEST(RpcWire, DispatchAddOp) {
    Tensor<float> a({2, 2}, {1, 2, 3, 4});
    Tensor<float> b({2, 2}, {10, 20, 30, 40});
    airt::rpc::ExecReq req;
    req.op_name = "add";
    req.inputs = {a, b};
    auto out = airt::rpc::dispatch_exec(req);
    EXPECT_FLOAT_EQ(out(0, 0), 11.0f);
    EXPECT_FLOAT_EQ(out(1, 1), 44.0f);
}

TEST(RpcWire, DispatchUnknownOpThrows) {
    airt::rpc::ExecReq req;
    req.op_name = "definitely_not_an_op";
    EXPECT_THROW({ (void)airt::rpc::dispatch_exec(req); }, std::invalid_argument);
}

// Tiny in-process server for the live socket test
namespace {
struct TinyServer {
    uint16_t port = 0;
    std::thread th;
    std::atomic<bool> stop{false};
    airt::rpc::Socket listener;

    void start(uint16_t p) {
        port = p;
        listener = airt::rpc::listen_tcp(p);
        th = std::thread([this] {
            int fd = ::accept(listener.fd(), nullptr, nullptr);
            if (fd < 0) return;
            try {
                auto frame = airt::rpc::recv_frame(fd);
                if (frame.type == airt::rpc::MsgType::PingReq) {
                    std::string info = "tinyserver-ok";
                    std::vector<char> buf(4 + info.size());
                    uint32_t len = static_cast<uint32_t>(info.size());
                    std::memcpy(buf.data(), &len, 4);
                    std::memcpy(buf.data() + 4, info.data(), info.size());
                    airt::rpc::send_frame(fd, airt::rpc::MsgType::PingRes, buf);
                }
                if (frame.type == airt::rpc::MsgType::ExecReq) {
                    auto req = airt::rpc::decode_exec_req(frame.payload);
                    auto out = airt::rpc::dispatch_exec(req);
                    auto bytes = airt::io::serialize_tensor(out);
                    airt::rpc::send_frame(fd, airt::rpc::MsgType::ExecRes, bytes);
                }
            } catch (...) {}
            ::close(fd);
        });
    }
    ~TinyServer() {
        listener.close();
        if (th.joinable()) th.join();
    }
};
}  // namespace

TEST(RpcSocket, PingAndExecuteOverLoopback) {
    TinyServer srv;
    srv.start(53111);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    airt::rpc::Client c("127.0.0.1", 53111);
    EXPECT_EQ(c.ping(), "tinyserver-ok");
}

TEST(RpcSocket, ExecuteOpOverLoopback) {
    TinyServer srv;
    srv.start(53112);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    airt::rpc::Client c("127.0.0.1", 53112);
    Tensor<float> a({2, 2}, {1, 2, 3, 4});
    Tensor<float> b({2, 2}, {10, 20, 30, 40});
    auto out = c.execute("add", {&a, &b});
    EXPECT_FLOAT_EQ(out(0, 0), 11.0f);
    EXPECT_FLOAT_EQ(out(1, 1), 44.0f);
}
