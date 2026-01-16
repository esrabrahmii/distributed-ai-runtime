// airt/rpc/wire.h — message framing.
//
// Each frame on the wire:
//   [magic: u32 'AIRT'][type: u32][payload_len: u64][payload: bytes]
//
// Message types and their payloads:
//   ExecReq:  [op_name_len: u32][op_name: bytes][n_inputs: u32][input_i: serialized tensor]*
//   ExecRes:  [output_tensor: serialized tensor]
//   ExecErr:  [err_msg_len: u32][err_msg: bytes]
//   PingReq:  empty
//   PingRes:  [info_len: u32][info: bytes]
//   Bye:      empty (graceful close)
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "airt/rpc/socket.h"

namespace airt::rpc {

inline constexpr uint32_t WIRE_MAGIC = 0x54524941u;  // "AIRT"

enum class MsgType : uint32_t {
    ExecReq = 1,
    ExecRes = 2,
    ExecErr = 3,
    PingReq = 4,
    PingRes = 5,
    Bye     = 6,
};

struct Frame {
    MsgType type = MsgType::Bye;
    std::vector<char> payload;
};

inline void send_frame(int fd, MsgType type, const std::vector<char>& payload) {
    uint32_t magic = WIRE_MAGIC;
    uint32_t t = static_cast<uint32_t>(type);
    uint64_t plen = payload.size();
    char header[16];
    std::memcpy(header + 0, &magic, 4);
    std::memcpy(header + 4, &t, 4);
    std::memcpy(header + 8, &plen, 8);
    send_all(fd, header, 16);
    if (plen > 0) send_all(fd, payload.data(), plen);
}

[[nodiscard]] inline Frame recv_frame(int fd) {
    char header[16];
    recv_all(fd, header, 16);
    uint32_t magic = 0, t = 0;
    uint64_t plen = 0;
    std::memcpy(&magic, header + 0, 4);
    std::memcpy(&t, header + 4, 4);
    std::memcpy(&plen, header + 8, 8);
    if (magic != WIRE_MAGIC) {
        throw std::runtime_error("airt::rpc::recv_frame: bad magic 0x" +
                                 std::to_string(magic));
    }
    Frame f;
    f.type = static_cast<MsgType>(t);
    if (plen > 0) {
        f.payload.resize(plen);
        recv_all(fd, f.payload.data(), plen);
    }
    return f;
}

}  // namespace airt::rpc
