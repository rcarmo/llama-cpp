#include "server-zhouyi.h"

#if defined(__linux__)
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace {
using clock_type = std::chrono::steady_clock;

bool transfer(int fd, void * data, size_t size, bool write, clock_type::time_point deadline) {
    auto * p = static_cast<char *>(data);
    while (size) {
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - clock_type::now()).count();
        if (ms <= 0) return false;
        struct pollfd poller{fd, short(write ? POLLOUT : POLLIN), 0};
        const int ready = poll(&poller, 1, int(ms));
        if (ready < 0 && errno == EINTR) continue;
        if (ready <= 0) return false;
        const ssize_t count = write ? send(fd, p, size, MSG_NOSIGNAL) : recv(fd, p, size, 0);
        if (count < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        if (count <= 0) return false;
        p += count;
        size -= size_t(count);
    }
    return true;
}

bool submit(void * user, const char * name, const int32_t ids[4], const void * input, float * result) {
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    const char * path = static_cast<const char *>(user);
    if (std::strlen(path) >= sizeof(addr.sun_path)) return false;
    std::strcpy(addr.sun_path, path);
    const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return false;
    struct close_fd { int fd; ~close_fd() { close(fd); } } guard{fd};
    // Never queue behind a saturated or unresponsive worker.
    if (connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) return false;
    ucred peer{};
    socklen_t len = sizeof(peer);
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &peer, &len) != 0 || peer.uid != geteuid()) return false;
    struct {
        char magic[8];
        char weight[64];
        int32_t experts[4];
    } header{{'Z','Q','4','T','I','L','E','1'}, {}, {}};
    if (std::strlen(name) >= sizeof(header.weight)) return false;
    std::strcpy(header.weight, name);
    std::memcpy(header.experts, ids, sizeof(header.experts));
    const auto deadline = clock_type::now() + std::chrono::milliseconds(12);
    char status = 0;
    constexpr size_t input_size = 4*24*2*(4+256+32);
    constexpr size_t output_count = 4*24*2048;
    if (!transfer(fd, &header, sizeof(header), true, deadline) ||
            !transfer(fd, const_cast<void *>(input), input_size, true, deadline) ||
            !transfer(fd, &status, 1, false, deadline) || status != 1 ||
            !transfer(fd, result, output_count*sizeof(float), false, deadline)) return false;
    for (size_t i = 0; i < output_count; ++i) if (!std::isfinite(result[i])) return false;
    return true;
}
} // namespace
#endif

server_zhouyi_scope::server_zhouyi_scope(bool prompt_only) {
#if defined(__linux__)
    if (!prompt_only) return;
    const char * path = std::getenv("LLAMA_ZHOUYI_SOCKET");
    if (!path || path[0] != '/') return;
    struct stat dev{}, sock{};
    if (stat("/dev/aipu", &dev) != 0 || !S_ISCHR(dev.st_mode) ||
            lstat(path, &sock) != 0 || !S_ISSOCK(sock.st_mode) || sock.st_uid != geteuid() || (sock.st_mode & 077) != 0) return;
    auto reg = ggml_backend_reg_by_name("CPU");
    if (!reg) return;
    set = reinterpret_cast<ggml_cpu_q4_tile_set_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_cpu_set_q4_tile_callback"));
    if (set) set(submit, const_cast<char *>(path));
#else
    (void) prompt_only;
#endif
}

server_zhouyi_scope::~server_zhouyi_scope() {
    if (set) set(nullptr, nullptr);
}
