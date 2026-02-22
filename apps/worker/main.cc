// apps/worker/main.cc — `airt_worker`. Listens for ExecReq frames, dispatches
// the op locally, returns ExecRes (or ExecErr on failure).
//
// Each accepted connection is handled on its own std::thread.
//
// Usage:  airt_worker [port]            (default 50051)
//         airt_worker --port 50052
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>

#include "airt/rpc/dispatcher.h"
#include "airt/rpc/socket.h"
#include "airt/rpc/wire.h"

namespace {

std::atomic<bool> g_shutdown{false};
std::atomic<size_t> g_ops_handled{0};

void on_sigint(int) { g_shutdown.store(true); }

void send_err(int fd, const std::string& msg) {
    std::vector<char> buf(4 + msg.size());
    uint32_t len = static_cast<uint32_t>(msg.size());
    std::memcpy(buf.data(), &len, 4);
    std::memcpy(buf.data() + 4, msg.data(), msg.size());
    airt::rpc::send_frame(fd, airt::rpc::MsgType::ExecErr, buf);
}

void send_ping_res(int fd, uint16_t port) {
    std::string info = "airt_worker ok port=" + std::to_string(port) +
                       " ops_handled=" + std::to_string(g_ops_handled.load());
    std::vector<char> buf(4 + info.size());
    uint32_t len = static_cast<uint32_t>(info.size());
    std::memcpy(buf.data(), &len, 4);
    std::memcpy(buf.data() + 4, info.data(), info.size());
    airt::rpc::send_frame(fd, airt::rpc::MsgType::PingRes, buf);
}

void handle_client(int fd, uint16_t port) {
    using namespace airt::rpc;
    try {
        while (!g_shutdown.load()) {
            auto frame = recv_frame(fd);
            if (frame.type == MsgType::Bye) break;
            if (frame.type == MsgType::PingReq) {
                send_ping_res(fd, port);
                continue;
            }
            if (frame.type == MsgType::ExecReq) {
                try {
                    auto req = decode_exec_req(frame.payload);
                    auto out = dispatch_exec(req);
                    auto bytes = airt::io::serialize_tensor(out);
                    send_frame(fd, MsgType::ExecRes, bytes);
                    g_ops_handled.fetch_add(1);
                } catch (const std::exception& e) {
                    send_err(fd, e.what());
                }
                continue;
            }
            // unknown — ignore
        }
    } catch (const std::exception& e) {
        // connection closed or error — log and exit handler
        std::cerr << "[worker:" << port << "] client gone: " << e.what() << "\n";
    }
    ::close(fd);
}

}  // namespace

int main(int argc, char** argv) {
    uint16_t port = 50051;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) port = static_cast<uint16_t>(std::stoi(argv[++i]));
        else if (a.size() > 0 && a[0] != '-') port = static_cast<uint16_t>(std::stoi(a));
    }

    std::signal(SIGINT, on_sigint);
    std::signal(SIGTERM, on_sigint);
    std::signal(SIGPIPE, SIG_IGN);  // never crash from a closed pipe

    auto listener = airt::rpc::listen_tcp(port);
    std::cout << "[worker:" << port << "] listening on tcp/" << port << " (pid="
              << ::getpid() << ")\n" << std::flush;

    while (!g_shutdown.load()) {
        sockaddr_in client_addr{};
        socklen_t len = sizeof(client_addr);
        int conn = ::accept(listener.fd(), reinterpret_cast<sockaddr*>(&client_addr), &len);
        if (conn < 0) {
            if (g_shutdown.load()) break;
            if (errno == EINTR) continue;
            std::cerr << "[worker:" << port << "] accept failed\n";
            break;
        }
        std::thread(handle_client, conn, port).detach();
    }

    std::cout << "[worker:" << port << "] shutdown — handled "
              << g_ops_handled.load() << " ops total\n";
    return 0;
}
