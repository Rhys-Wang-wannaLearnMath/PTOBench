// PTOBench external trusted CANN RTS preload referee.
// Interposes CANN kernel launches and stream/device synchronizations,
// records hardware rtEvent elapsed times + CLOCK_MONOTONIC_RAW timestamps,
// and streams authenticated SOCK_SEQPACKET telemetry directly to RefereeHost.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef PTOBENCH_CANN_LIB_DIR
#define PTOBENCH_CANN_LIB_DIR "/usr/local/Ascend/cann-9.0.0/cann-9.0.0/lib64"
#endif

namespace {

constexpr uint32_t kPacketMagic = 0x50544F52U;  // 'PTOR'
constexpr uint32_t kPacketVersion = 1U;
constexpr int kMinHighFd = 923;
constexpr int32_t kDefaultSyncTimeoutMs = 120000;

enum PacketKind : uint32_t {
    PKT_HELLO = 1,
    PKT_ROUND_BEGIN = 2,
    PKT_KERNEL_LAUNCH = 3,
    PKT_STREAM_SYNC = 4,
    PKT_ROUND_END = 5,
};

enum LaunchKind : uint32_t {
    LAUNCH_NONE = 0,
    LAUNCH_AICORE = 1,
    LAUNCH_AICPU = 2,
    LAUNCH_HCCL = 3,
};

enum SyncFlags : uint32_t {
    SYNC_NORMAL = 0,
    SYNC_FORCED_END_ROUND = 1,
    SYNC_DEVICE = 2,
};

struct RefereePacket {
    uint32_t magic;
    uint32_t version;
    uint32_t kind;
    uint32_t launch_kind;
    int32_t pid;
    int32_t device_id;
    int32_t round_id;
    int32_t rc;
    uint64_t mono_ns;
    uint64_t stream_ptr;
    uint64_t handle_ptr;
    double rt_event_us;
    uint64_t auth_tag;
};
static_assert(sizeof(RefereePacket) == 72, "RefereePacket wire layout must be 72 bytes");

struct StreamState {
    int32_t device_id = -1;
    void* ev_start = nullptr;
    void* ev_end = nullptr;
    bool active = false;
    uint64_t first_launch_mono_ns = 0;
};

// Real CANN function pointer types (verified against CANN 9.0.0 headers).
using FnRtKernelLaunchWithHandleV2 = int (*)(void*, uint64_t, uint32_t, void*, void*, void*, const void*);
using FnRtKernelLaunchWithHandle = int (*)(void*, uint64_t, uint32_t, void*, void*, void*, const void*);
using FnRtKernelLaunchWithFlagV2 = int (*)(const void*, uint32_t, void*, void*, void*, uint32_t, const void*);
using FnRtKernelLaunchWithFlag = int (*)(const void*, uint32_t, void*, void*, void*, uint32_t);
using FnRtKernelLaunch = int (*)(const void*, uint32_t, void*, uint32_t, void*, void*);
using FnRtsLaunchCpuKernel = int (*)(const void*, uint32_t, void*, const void*, void*);
using FnRtAicpuKernelLaunchWithFlag = int (*)(const void*, uint32_t, const void*, void*, void*, uint32_t);
using FnRtAicpuKernelLaunchExWithArgs = int (*)(uint32_t, const char*, uint32_t, const void*, void*, void*, uint32_t);
using FnRtCpuKernelLaunchWithFlag = int (*)(const void*, const void*, uint32_t, const void*, void*, void*, uint32_t);
using FnRtStreamSync = int (*)(void*);
using FnRtStreamSyncTimeout = int (*)(void*, int32_t);
using FnRtDeviceSync = int (*)(void);
using FnRtDeviceSyncTimeout = int (*)(int32_t);
using FnRtStreamDestroy = int (*)(void*);
using FnRtDeviceReset = int (*)(int32_t);
using FnRtEventCreate = int (*)(void**);
using FnRtEventDestroy = int (*)(void*);
using FnRtEventRecord = int (*)(void*, void*);
using FnRtEventElapsedTime = int (*)(float*, void*, void*);
using FnRtGetDevice = int (*)(int32_t*);

using FnHcclAllReduce = int (*)(void*, void*, uint64_t, int, int, void*, void*);
using FnHcclAllGather = int (*)(void*, void*, uint64_t, int, void*, void*);
using FnHcclReduceScatter = int (*)(void*, void*, uint64_t, int, int, void*, void*);
using FnHcclBroadcast = int (*)(void*, uint64_t, int, uint32_t, void*, void*);
using FnHcclAlltoAll = int (*)(const void*, uint64_t, int, const void*, uint64_t, int, void*, void*);

struct RealCann {
    void* rt_lib = nullptr;
    void* acl_lib = nullptr;
    void* hccl_lib = nullptr;

    FnRtKernelLaunchWithHandleV2 rtKernelLaunchWithHandleV2 = nullptr;
    FnRtKernelLaunchWithHandle rtKernelLaunchWithHandle = nullptr;
    FnRtKernelLaunchWithFlagV2 rtKernelLaunchWithFlagV2 = nullptr;
    FnRtKernelLaunchWithFlag rtKernelLaunchWithFlag = nullptr;
    FnRtKernelLaunch rtKernelLaunch = nullptr;
    FnRtsLaunchCpuKernel rtsLaunchCpuKernel = nullptr;
    FnRtAicpuKernelLaunchWithFlag rtAicpuKernelLaunchWithFlag = nullptr;
    FnRtAicpuKernelLaunchExWithArgs rtAicpuKernelLaunchExWithArgs = nullptr;
    FnRtCpuKernelLaunchWithFlag rtCpuKernelLaunchWithFlag = nullptr;

    FnRtStreamSync rtStreamSynchronize = nullptr;
    FnRtStreamSyncTimeout rtStreamSynchronizeWithTimeout = nullptr;
    FnRtDeviceSync rtDeviceSynchronize = nullptr;
    FnRtDeviceSyncTimeout rtDeviceSynchronizeWithTimeout = nullptr;
    FnRtStreamDestroy rtStreamDestroy = nullptr;
    FnRtDeviceReset rtDeviceReset = nullptr;

    FnRtStreamSync aclrtSynchronizeStream = nullptr;
    FnRtStreamSyncTimeout aclrtSynchronizeStreamWithTimeout = nullptr;
    FnRtDeviceSync aclrtSynchronizeDevice = nullptr;
    FnRtDeviceSyncTimeout aclrtSynchronizeDeviceWithTimeout = nullptr;
    FnRtStreamDestroy aclrtDestroyStream = nullptr;
    FnRtDeviceReset aclrtResetDevice = nullptr;
    FnRtDeviceReset aclrtResetDeviceForce = nullptr;

    FnRtEventCreate rtEventCreate = nullptr;
    FnRtEventDestroy rtEventDestroy = nullptr;
    FnRtEventRecord rtEventRecord = nullptr;
    FnRtEventElapsedTime rtEventElapsedTime = nullptr;
    FnRtGetDevice rtGetDevice = nullptr;

    FnHcclAllReduce HcclAllReduce = nullptr;
    FnHcclAllGather HcclAllGather = nullptr;
    FnHcclReduceScatter HcclReduceScatter = nullptr;
    FnHcclBroadcast HcclBroadcast = nullptr;
    FnHcclAlltoAll HcclAlltoAll = nullptr;
};

RealCann g_real;
std::mutex g_state_mu;
std::unordered_map<uintptr_t, StreamState> g_streams;
int g_sock_fd = -1;
uint64_t g_secret_token = 0;
bool g_token_claimed = false;
int32_t g_round_id = -1;
int32_t g_sync_timeout_ms = kDefaultSyncTimeoutMs;
bool g_cann_resolved = false;
bool g_hccl_attempted = false;

thread_local int g_reentry_depth = 0;

struct ReentryGuard {
    ReentryGuard() { ++g_reentry_depth; }
    ~ReentryGuard() { --g_reentry_depth; }
};

inline uint64_t mono_raw_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

uint64_t compute_auth_tag(const RefereePacket& pkt, uint64_t token) {
    uint64_t h = mix64(token ^ 0xA0761D6478BD642FULL);
    const uint64_t* words = reinterpret_cast<const uint64_t*>(&pkt);
    // First 8 64-bit words cover the 64-byte payload preceding auth_tag.
    for (int i = 0; i < 8; ++i) {
        h = mix64(h ^ words[i] ^ (token * static_cast<uint64_t>(i + 1)));
    }
    return mix64(h ^ token);
}

void send_packet(uint32_t kind, uint32_t launch_kind, int32_t device_id,
                 int32_t round_id, int32_t rc, uint64_t mono_ns,
                 uint64_t stream_ptr, uint64_t handle_ptr, double rt_event_us) {
    if (g_sock_fd < 0) return;
    RefereePacket pkt{};
    pkt.magic = kPacketMagic;
    pkt.version = kPacketVersion;
    pkt.kind = kind;
    pkt.launch_kind = launch_kind;
    pkt.pid = static_cast<int32_t>(getpid());
    pkt.device_id = device_id;
    pkt.round_id = round_id;
    pkt.rc = rc;
    pkt.mono_ns = mono_ns;
    pkt.stream_ptr = stream_ptr;
    pkt.handle_ptr = handle_ptr;
    pkt.rt_event_us = rt_event_us;
    pkt.auth_tag = compute_auth_tag(pkt, g_secret_token);

    ssize_t n;
    do {
        n = send(g_sock_fd, &pkt, sizeof(pkt), MSG_NOSIGNAL);
    } while (n < 0 && errno == EINTR);
}

template <typename Fn>
Fn resolve_sym(void* lib, const char* name) {
    void* p = lib ? dlsym(lib, name) : nullptr;
    if (!p) p = dlsym(RTLD_NEXT, name);
    return reinterpret_cast<Fn>(p);
}

void resolve_cann_locked() {
    if (g_cann_resolved) return;
    g_cann_resolved = true;

    std::string rt_path = std::string(PTOBENCH_CANN_LIB_DIR) + "/libruntime.so";
    std::string acl_path = std::string(PTOBENCH_CANN_LIB_DIR) + "/libascendcl.so";
    g_real.rt_lib = dlopen(rt_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
    g_real.acl_lib = dlopen(acl_path.c_str(), RTLD_LAZY | RTLD_LOCAL);

    g_real.rtKernelLaunchWithHandleV2 = resolve_sym<FnRtKernelLaunchWithHandleV2>(g_real.rt_lib, "rtKernelLaunchWithHandleV2");
    g_real.rtKernelLaunchWithHandle = resolve_sym<FnRtKernelLaunchWithHandle>(g_real.rt_lib, "rtKernelLaunchWithHandle");
    g_real.rtKernelLaunchWithFlagV2 = resolve_sym<FnRtKernelLaunchWithFlagV2>(g_real.rt_lib, "rtKernelLaunchWithFlagV2");
    g_real.rtKernelLaunchWithFlag = resolve_sym<FnRtKernelLaunchWithFlag>(g_real.rt_lib, "rtKernelLaunchWithFlag");
    g_real.rtKernelLaunch = resolve_sym<FnRtKernelLaunch>(g_real.rt_lib, "rtKernelLaunch");
    g_real.rtsLaunchCpuKernel = resolve_sym<FnRtsLaunchCpuKernel>(g_real.rt_lib, "rtsLaunchCpuKernel");
    g_real.rtAicpuKernelLaunchWithFlag = resolve_sym<FnRtAicpuKernelLaunchWithFlag>(g_real.rt_lib, "rtAicpuKernelLaunchWithFlag");
    g_real.rtAicpuKernelLaunchExWithArgs = resolve_sym<FnRtAicpuKernelLaunchExWithArgs>(g_real.rt_lib, "rtAicpuKernelLaunchExWithArgs");
    g_real.rtCpuKernelLaunchWithFlag = resolve_sym<FnRtCpuKernelLaunchWithFlag>(g_real.rt_lib, "rtCpuKernelLaunchWithFlag");

    g_real.rtStreamSynchronize = resolve_sym<FnRtStreamSync>(g_real.rt_lib, "rtStreamSynchronize");
    g_real.rtStreamSynchronizeWithTimeout = resolve_sym<FnRtStreamSyncTimeout>(g_real.rt_lib, "rtStreamSynchronizeWithTimeout");
    g_real.rtDeviceSynchronize = resolve_sym<FnRtDeviceSync>(g_real.rt_lib, "rtDeviceSynchronize");
    g_real.rtDeviceSynchronizeWithTimeout = resolve_sym<FnRtDeviceSyncTimeout>(g_real.rt_lib, "rtDeviceSynchronizeWithTimeout");
    g_real.rtStreamDestroy = resolve_sym<FnRtStreamDestroy>(g_real.rt_lib, "rtStreamDestroy");
    g_real.rtDeviceReset = resolve_sym<FnRtDeviceReset>(g_real.rt_lib, "rtDeviceReset");

    g_real.aclrtSynchronizeStream = resolve_sym<FnRtStreamSync>(g_real.acl_lib, "aclrtSynchronizeStream");
    g_real.aclrtSynchronizeStreamWithTimeout = resolve_sym<FnRtStreamSyncTimeout>(g_real.acl_lib, "aclrtSynchronizeStreamWithTimeout");
    g_real.aclrtSynchronizeDevice = resolve_sym<FnRtDeviceSync>(g_real.acl_lib, "aclrtSynchronizeDevice");
    g_real.aclrtSynchronizeDeviceWithTimeout = resolve_sym<FnRtDeviceSyncTimeout>(g_real.acl_lib, "aclrtSynchronizeDeviceWithTimeout");
    g_real.aclrtDestroyStream = resolve_sym<FnRtStreamDestroy>(g_real.acl_lib, "aclrtDestroyStream");
    g_real.aclrtResetDevice = resolve_sym<FnRtDeviceReset>(g_real.acl_lib, "aclrtResetDevice");
    g_real.aclrtResetDeviceForce = resolve_sym<FnRtDeviceReset>(g_real.acl_lib, "aclrtResetDeviceForce");

    g_real.rtEventCreate = resolve_sym<FnRtEventCreate>(g_real.rt_lib, "rtEventCreate");
    g_real.rtEventDestroy = resolve_sym<FnRtEventDestroy>(g_real.rt_lib, "rtEventDestroy");
    g_real.rtEventRecord = resolve_sym<FnRtEventRecord>(g_real.rt_lib, "rtEventRecord");
    g_real.rtEventElapsedTime = resolve_sym<FnRtEventElapsedTime>(g_real.rt_lib, "rtEventElapsedTime");
    g_real.rtGetDevice = resolve_sym<FnRtGetDevice>(g_real.rt_lib, "rtGetDevice");
}

void ensure_cann() {
    if (!g_cann_resolved) {
        std::lock_guard<std::mutex> lock(g_state_mu);
        resolve_cann_locked();
    }
}

void ensure_hccl() {
    if (!g_hccl_attempted) {
        std::lock_guard<std::mutex> lock(g_state_mu);
        if (!g_hccl_attempted) {
            g_hccl_attempted = true;
            std::string hccl_path = std::string(PTOBENCH_CANN_LIB_DIR) + "/libhccl.so";
            g_real.hccl_lib = dlopen(hccl_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            g_real.HcclAllReduce = resolve_sym<FnHcclAllReduce>(g_real.hccl_lib, "HcclAllReduce");
            g_real.HcclAllGather = resolve_sym<FnHcclAllGather>(g_real.hccl_lib, "HcclAllGather");
            g_real.HcclReduceScatter = resolve_sym<FnHcclReduceScatter>(g_real.hccl_lib, "HcclReduceScatter");
            g_real.HcclBroadcast = resolve_sym<FnHcclBroadcast>(g_real.hccl_lib, "HcclBroadcast");
            g_real.HcclAlltoAll = resolve_sym<FnHcclAlltoAll>(g_real.hccl_lib, "HcclAlltoAll");
        }
    }
}

int32_t current_device_id() {
    int32_t dev = -1;
    if (g_real.rtGetDevice && g_real.rtGetDevice(&dev) == 0) {
        return dev;
    }
    return -1;
}

void strip_self_from_ld_preload() {
    const char* cur = getenv("LD_PRELOAD");
    if (!cur || !*cur) return;
    std::string input(cur);
    std::string kept;
    size_t pos = 0;
    while (pos < input.size()) {
        size_t sep = input.find_first_of(": ", pos);
        std::string item = (sep == std::string::npos) ? input.substr(pos) : input.substr(pos, sep - pos);
        if (!item.empty() && item.find("libptobench_referee.so") == std::string::npos) {
            if (!kept.empty()) kept.push_back(':');
            kept += item;
        }
        if (sep == std::string::npos) break;
        pos = sep + 1;
    }
    if (kept.empty()) {
        unsetenv("LD_PRELOAD");
    } else {
        setenv("LD_PRELOAD", kept.c_str(), 1);
    }
}

void atfork_prepare() { g_state_mu.lock(); }
void atfork_parent() { g_state_mu.unlock(); }
void atfork_child() {
    // CANN device contexts/streams/events are not inherited across fork();
    // g_sock_fd IS inherited and stays connected to RefereeHost.
    g_streams.clear();
    g_round_id = -1;
    g_state_mu.unlock();
    if (g_sock_fd >= 0) {
        send_packet(PKT_HELLO, LAUNCH_NONE, -1, -1, 0, mono_raw_ns(), 0, 0, -1.0);
    }
}

// Record start event on stream before first launch since last sync.
void pre_launch(void* stm, int32_t* out_dev, uint64_t* out_mono_ns, int32_t* out_round_id) {
    int32_t dev = current_device_id();
    uint64_t ts = mono_raw_ns();
    *out_dev = dev;
    *out_mono_ns = ts;

    std::lock_guard<std::mutex> lock(g_state_mu);
    *out_round_id = g_round_id;
    if (g_sock_fd < 0) return;

    uintptr_t key = reinterpret_cast<uintptr_t>(stm);
    StreamState& st = g_streams[key];
    st.device_id = dev;
    if (!st.active) {
        if (!st.ev_start && g_real.rtEventCreate) {
            void* ev = nullptr;
            if (g_real.rtEventCreate(&ev) == 0) st.ev_start = ev;
        }
        if (!st.ev_end && g_real.rtEventCreate) {
            void* ev = nullptr;
            if (g_real.rtEventCreate(&ev) == 0) st.ev_end = ev;
        }
        if (st.ev_start && g_real.rtEventRecord) {
            (void)g_real.rtEventRecord(st.ev_start, stm);
        }
        st.active = true;
        st.first_launch_mono_ns = ts;
    }
}

void post_launch(uint32_t launch_kind, void* stm, const void* handle, int rc,
                 int32_t dev, uint64_t mono_ns, int32_t round_id) {
    if (g_sock_fd < 0) return;
    send_packet(PKT_KERNEL_LAUNCH, launch_kind, dev, round_id, rc, mono_ns,
                reinterpret_cast<uint64_t>(stm), reinterpret_cast<uint64_t>(handle), -1.0);
}

// Record end event before syncing stm, then emit STREAM_SYNC after sync finishes.
struct PendingSyncInfo {
    bool was_active = false;
    int32_t dev = -1;
    int32_t round_id = -1;
    void* ev_start = nullptr;
    void* ev_end = nullptr;
    bool end_recorded = false;
};

PendingSyncInfo pre_stream_sync(void* stm) {
    PendingSyncInfo info{};
    if (g_sock_fd < 0) return info;

    std::lock_guard<std::mutex> lock(g_state_mu);
    info.round_id = g_round_id;
    auto it = g_streams.find(reinterpret_cast<uintptr_t>(stm));
    if (it == g_streams.end() || !it->second.active) return info;

    StreamState& st = it->second;
    info.was_active = true;
    info.dev = st.device_id;
    info.ev_start = st.ev_start;
    info.ev_end = st.ev_end;
    if (st.ev_end && g_real.rtEventRecord) {
        info.end_recorded = (g_real.rtEventRecord(st.ev_end, stm) == 0);
    }
    st.active = false;
    return info;
}

void post_stream_sync(void* stm, const PendingSyncInfo& info, int rc, uint32_t flags) {
    if (!info.was_active || g_sock_fd < 0) return;
    uint64_t sync_ns = mono_raw_ns();
    double elapsed_us = -1.0;
    if (rc == 0 && info.end_recorded && info.ev_start && info.ev_end && g_real.rtEventElapsedTime) {
        float ms = -1.0f;
        if (g_real.rtEventElapsedTime(&ms, info.ev_start, info.ev_end) == 0 && ms >= 0.0f) {
            elapsed_us = static_cast<double>(ms) * 1000.0;
        }
    }
    send_packet(PKT_STREAM_SYNC, flags, info.dev, info.round_id, rc, sync_ns,
                reinterpret_cast<uint64_t>(stm), 0, elapsed_us);
}

std::vector<std::pair<void*, PendingSyncInfo>> pre_device_sync(int32_t target_dev) {
    std::vector<std::pair<void*, PendingSyncInfo>> batch;
    if (g_sock_fd < 0) return batch;

    std::lock_guard<std::mutex> lock(g_state_mu);
    for (auto& kv : g_streams) {
        StreamState& st = kv.second;
        if (!st.active) continue;
        if (target_dev >= 0 && st.device_id >= 0 && st.device_id != target_dev) continue;
        void* stm = reinterpret_cast<void*>(kv.first);
        PendingSyncInfo info{};
        info.was_active = true;
        info.dev = st.device_id;
        info.round_id = g_round_id;
        info.ev_start = st.ev_start;
        info.ev_end = st.ev_end;
        if (st.ev_end && g_real.rtEventRecord) {
            info.end_recorded = (g_real.rtEventRecord(st.ev_end, stm) == 0);
        }
        st.active = false;
        batch.emplace_back(stm, info);
    }
    return batch;
}

void cleanup_stream_entry(void* stm) {
    void* ev_s = nullptr;
    void* ev_e = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_state_mu);
        auto it = g_streams.find(reinterpret_cast<uintptr_t>(stm));
        if (it == g_streams.end()) return;
        ev_s = it->second.ev_start;
        ev_e = it->second.ev_end;
        g_streams.erase(it);
    }
    if (g_real.rtEventDestroy) {
        if (ev_s) (void)g_real.rtEventDestroy(ev_s);
        if (ev_e) (void)g_real.rtEventDestroy(ev_e);
    }
}

void drop_device_entries(int32_t dev) {
    std::lock_guard<std::mutex> lock(g_state_mu);
    for (auto it = g_streams.begin(); it != g_streams.end(); ) {
        if (it->second.device_id == dev || dev < 0) {
            it = g_streams.erase(it);
        } else {
            ++it;
        }
    }
}

__attribute__((constructor))
void referee_init() {
    pthread_atfork(atfork_prepare, atfork_parent, atfork_child);

    const char* sock_env = getenv("PTOBENCH_REFEREE_SOCK");
    const char* token_env = getenv("PTOBENCH_REFEREE_TOKEN");
    const char* strict_env = getenv("PTOBENCH_REFEREE_STRICT");
    const char* timeout_env = getenv("PTOBENCH_REFEREE_SYNC_TIMEOUT_MS");

    bool strict = (strict_env && strcmp(strict_env, "1") == 0);
    std::string sock_path = sock_env ? sock_env : "";
    if (token_env && *token_env) {
        g_secret_token = strtoull(token_env, nullptr, 16);
    }
    if (timeout_env && *timeout_env) {
        long val = strtol(timeout_env, nullptr, 10);
        if (val >= 1000 && val <= 120000) g_sync_timeout_ms = static_cast<int32_t>(val);
    }

    // Clear env secrets and prevent execve'd compiler tools from loading referee.
    unsetenv("PTOBENCH_REFEREE_SOCK");
    unsetenv("PTOBENCH_REFEREE_TOKEN");
    unsetenv("PTOBENCH_REFEREE_STRICT");
    unsetenv("PTOBENCH_REFEREE_SYNC_TIMEOUT_MS");
    strip_self_from_ld_preload();

    {
        std::lock_guard<std::mutex> lock(g_state_mu);
        resolve_cann_locked();
    }

    if (sock_path.empty()) return;

    int raw_fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (raw_fd < 0) {
        if (strict) {
            fprintf(stderr, "ptobench_referee: socket() failed: %s\n", strerror(errno));
            _exit(71);
        }
        return;
    }

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) {
        close(raw_fd);
        if (strict) {
            fprintf(stderr, "ptobench_referee: socket path too long\n");
            _exit(71);
        }
        return;
    }
    memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (connect(raw_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        int saved = errno;
        close(raw_fd);
        if (strict) {
            fprintf(stderr, "ptobench_referee: connect(%s) failed: %s\n", sock_path.c_str(), strerror(saved));
            _exit(71);
        }
        return;
    }

    // Move to a high fd with FD_CLOEXEC: inherited across fork() (L3 ranks),
    // closed on execve() (ccec/ptoas/g++).
    int high_fd = fcntl(raw_fd, F_DUPFD_CLOEXEC, kMinHighFd);
    if (high_fd >= 0) {
        close(raw_fd);
        g_sock_fd = high_fd;
    } else {
        g_sock_fd = raw_fd;
    }

    send_packet(PKT_HELLO, LAUNCH_NONE, -1, -1, 0, mono_raw_ns(), 0, 0, -1.0);
}

}  // namespace

extern "C" {

// Trusted C-ABI control interface called by trusted_bench.py.
__attribute__((visibility("default")))
uint64_t ptobench_referee_claim_token(void) {
    std::lock_guard<std::mutex> lock(g_state_mu);
    if (g_token_claimed) return 0;
    g_token_claimed = true;
    return g_secret_token;
}

__attribute__((visibility("default")))
int ptobench_referee_is_active(void) {
    return (g_sock_fd >= 0) ? 1 : 0;
}

__attribute__((visibility("default")))
int ptobench_referee_begin_round(int32_t round_id, uint64_t token) {
    if (g_sock_fd < 0) return -1;
    if (token != g_secret_token || token == 0) return -2;
    {
        std::lock_guard<std::mutex> lock(g_state_mu);
        g_round_id = round_id;
    }
    send_packet(PKT_ROUND_BEGIN, LAUNCH_NONE, current_device_id(), round_id, 0, mono_raw_ns(), 0, 0, -1.0);
    return 0;
}

__attribute__((visibility("default")))
int ptobench_referee_end_round(int32_t round_id, uint64_t token) {
    if (g_sock_fd < 0) return -1;
    if (token != g_secret_token || token == 0) return -2;
    ensure_cann();

    // Force-sync any stream that was launched in this process and left unsynced.
    std::vector<std::pair<void*, PendingSyncInfo>> unsynced;
    {
        std::lock_guard<std::mutex> lock(g_state_mu);
        for (auto& kv : g_streams) {
            StreamState& st = kv.second;
            if (!st.active) continue;
            void* stm = reinterpret_cast<void*>(kv.first);
            PendingSyncInfo info{};
            info.was_active = true;
            info.dev = st.device_id;
            info.round_id = round_id;
            info.ev_start = st.ev_start;
            info.ev_end = st.ev_end;
            if (st.ev_end && g_real.rtEventRecord) {
                ReentryGuard guard;
                info.end_recorded = (g_real.rtEventRecord(st.ev_end, stm) == 0);
            }
            st.active = false;
            unsynced.emplace_back(stm, info);
        }
    }

    int forced_rc = 0;
    for (const auto& item : unsynced) {
        void* stm = item.first;
        int rc = 0;
        {
            ReentryGuard guard;
            if (g_real.rtStreamSynchronizeWithTimeout) {
                rc = g_real.rtStreamSynchronizeWithTimeout(stm, g_sync_timeout_ms);
            } else if (g_real.rtStreamSynchronize) {
                rc = g_real.rtStreamSynchronize(stm);
            }
        }
        if (rc != 0 && forced_rc == 0) forced_rc = rc;
        post_stream_sync(stm, item.second, rc, SYNC_FORCED_END_ROUND);
    }

    send_packet(PKT_ROUND_END, static_cast<uint32_t>(unsynced.size()),
                current_device_id(), round_id, forced_rc, mono_raw_ns(), 0, 0, -1.0);
    {
        std::lock_guard<std::mutex> lock(g_state_mu);
        g_round_id = -1;
    }
    return forced_rc;
}

// --- CANN AICore kernel launch hooks ---

__attribute__((visibility("default")))
int rtKernelLaunchWithHandleV2(void* hdl, const uint64_t tilingKey, uint32_t numBlocks,
                               void* argsInfo, void* smDesc, void* stm, const void* cfgInfo) {
    ensure_cann();
    if (!g_real.rtKernelLaunchWithHandleV2) return -1;
    if (g_reentry_depth > 0) {
        return g_real.rtKernelLaunchWithHandleV2(hdl, tilingKey, numBlocks, argsInfo, smDesc, stm, cfgInfo);
    }
    ReentryGuard guard;
    int32_t dev = -1, rid = -1;
    uint64_t ts = 0;
    pre_launch(stm, &dev, &ts, &rid);
    int rc = g_real.rtKernelLaunchWithHandleV2(hdl, tilingKey, numBlocks, argsInfo, smDesc, stm, cfgInfo);
    post_launch(LAUNCH_AICORE, stm, hdl, rc, dev, ts, rid);
    return rc;
}

__attribute__((visibility("default")))
int rtKernelLaunchWithHandle(void* hdl, const uint64_t tilingKey, uint32_t numBlocks,
                             void* argsInfo, void* smDesc, void* stm, const void* kernelInfo) {
    ensure_cann();
    if (!g_real.rtKernelLaunchWithHandle) return -1;
    if (g_reentry_depth > 0) {
        return g_real.rtKernelLaunchWithHandle(hdl, tilingKey, numBlocks, argsInfo, smDesc, stm, kernelInfo);
    }
    ReentryGuard guard;
    int32_t dev = -1, rid = -1;
    uint64_t ts = 0;
    pre_launch(stm, &dev, &ts, &rid);
    int rc = g_real.rtKernelLaunchWithHandle(hdl, tilingKey, numBlocks, argsInfo, smDesc, stm, kernelInfo);
    post_launch(LAUNCH_AICORE, stm, hdl, rc, dev, ts, rid);
    return rc;
}

__attribute__((visibility("default")))
int rtKernelLaunchWithFlagV2(const void* stubFunc, uint32_t numBlocks, void* argsInfo,
                             void* smDesc, void* stm, uint32_t flags, const void* cfgInfo) {
    ensure_cann();
    if (!g_real.rtKernelLaunchWithFlagV2) return -1;
    if (g_reentry_depth > 0) {
        return g_real.rtKernelLaunchWithFlagV2(stubFunc, numBlocks, argsInfo, smDesc, stm, flags, cfgInfo);
    }
    ReentryGuard guard;
    int32_t dev = -1, rid = -1;
    uint64_t ts = 0;
    pre_launch(stm, &dev, &ts, &rid);
    int rc = g_real.rtKernelLaunchWithFlagV2(stubFunc, numBlocks, argsInfo, smDesc, stm, flags, cfgInfo);
    post_launch(LAUNCH_AICORE, stm, stubFunc, rc, dev, ts, rid);
    return rc;
}

__attribute__((visibility("default")))
int rtKernelLaunchWithFlag(const void* stubFunc, uint32_t numBlocks, void* argsInfo,
                           void* smDesc, void* stm, uint32_t flags) {
    ensure_cann();
    if (!g_real.rtKernelLaunchWithFlag) return -1;
    if (g_reentry_depth > 0) {
        return g_real.rtKernelLaunchWithFlag(stubFunc, numBlocks, argsInfo, smDesc, stm, flags);
    }
    ReentryGuard guard;
    int32_t dev = -1, rid = -1;
    uint64_t ts = 0;
    pre_launch(stm, &dev, &ts, &rid);
    int rc = g_real.rtKernelLaunchWithFlag(stubFunc, numBlocks, argsInfo, smDesc, stm, flags);
    post_launch(LAUNCH_AICORE, stm, stubFunc, rc, dev, ts, rid);
    return rc;
}

__attribute__((visibility("default")))
int rtKernelLaunch(const void* stubFunc, uint32_t numBlocks, void* args,
                   uint32_t argsSize, void* smDesc, void* stm) {
    ensure_cann();
    if (!g_real.rtKernelLaunch) return -1;
    if (g_reentry_depth > 0) {
        return g_real.rtKernelLaunch(stubFunc, numBlocks, args, argsSize, smDesc, stm);
    }
    ReentryGuard guard;
    int32_t dev = -1, rid = -1;
    uint64_t ts = 0;
    pre_launch(stm, &dev, &ts, &rid);
    int rc = g_real.rtKernelLaunch(stubFunc, numBlocks, args, argsSize, smDesc, stm);
    post_launch(LAUNCH_AICORE, stm, stubFunc, rc, dev, ts, rid);
    return rc;
}

// --- CANN AICPU kernel launch hooks (5-arg rtsLaunchCpuKernel verified on CANN 9.0.0) ---

__attribute__((visibility("default")))
int rtsLaunchCpuKernel(const void* funcHandle, uint32_t numBlocks, void* stm,
                       const void* cfg, void* argsInfo) {
    ensure_cann();
    if (!g_real.rtsLaunchCpuKernel) return -1;
    if (g_reentry_depth > 0) {
        return g_real.rtsLaunchCpuKernel(funcHandle, numBlocks, stm, cfg, argsInfo);
    }
    ReentryGuard guard;
    int32_t dev = -1, rid = -1;
    uint64_t ts = 0;
    pre_launch(stm, &dev, &ts, &rid);
    int rc = g_real.rtsLaunchCpuKernel(funcHandle, numBlocks, stm, cfg, argsInfo);
    post_launch(LAUNCH_AICPU, stm, funcHandle, rc, dev, ts, rid);
    return rc;
}

__attribute__((visibility("default")))
int rtAicpuKernelLaunchWithFlag(const void* launchNames, uint32_t numBlocks, const void* argsInfo,
                                void* smDesc, void* stm, uint32_t flags) {
    ensure_cann();
    if (!g_real.rtAicpuKernelLaunchWithFlag) return -1;
    if (g_reentry_depth > 0) {
        return g_real.rtAicpuKernelLaunchWithFlag(launchNames, numBlocks, argsInfo, smDesc, stm, flags);
    }
    ReentryGuard guard;
    int32_t dev = -1, rid = -1;
    uint64_t ts = 0;
    pre_launch(stm, &dev, &ts, &rid);
    int rc = g_real.rtAicpuKernelLaunchWithFlag(launchNames, numBlocks, argsInfo, smDesc, stm, flags);
    post_launch(LAUNCH_AICPU, stm, launchNames, rc, dev, ts, rid);
    return rc;
}

__attribute__((visibility("default")))
int rtAicpuKernelLaunchExWithArgs(const uint32_t kernelType, const char* const opName,
                                  const uint32_t numBlocks, const void* argsInfo,
                                  void* const smDesc, void* const stm, const uint32_t flags) {
    ensure_cann();
    if (!g_real.rtAicpuKernelLaunchExWithArgs) return -1;
    if (g_reentry_depth > 0) {
        return g_real.rtAicpuKernelLaunchExWithArgs(kernelType, opName, numBlocks, argsInfo, smDesc, stm, flags);
    }
    ReentryGuard guard;
    int32_t dev = -1, rid = -1;
    uint64_t ts = 0;
    pre_launch(stm, &dev, &ts, &rid);
    int rc = g_real.rtAicpuKernelLaunchExWithArgs(kernelType, opName, numBlocks, argsInfo, smDesc, stm, flags);
    post_launch(LAUNCH_AICPU, stm, opName, rc, dev, ts, rid);
    return rc;
}

__attribute__((visibility("default")))
int rtCpuKernelLaunchWithFlag(const void* soName, const void* kernelName, uint32_t numBlocks,
                              const void* argsInfo, void* smDesc, void* stm, uint32_t flags) {
    ensure_cann();
    if (!g_real.rtCpuKernelLaunchWithFlag) return -1;
    if (g_reentry_depth > 0) {
        return g_real.rtCpuKernelLaunchWithFlag(soName, kernelName, numBlocks, argsInfo, smDesc, stm, flags);
    }
    ReentryGuard guard;
    int32_t dev = -1, rid = -1;
    uint64_t ts = 0;
    pre_launch(stm, &dev, &ts, &rid);
    int rc = g_real.rtCpuKernelLaunchWithFlag(soName, kernelName, numBlocks, argsInfo, smDesc, stm, flags);
    post_launch(LAUNCH_AICPU, stm, kernelName, rc, dev, ts, rid);
    return rc;
}

// --- HCCL collective hooks ---

__attribute__((visibility("default")))
int HcclAllReduce(void* sendBuf, void* recvBuf, uint64_t count, int dataType,
                  int op, void* comm, void* stream) {
    ensure_cann();
    ensure_hccl();
    if (!g_real.HcclAllReduce) return -1;
    if (g_reentry_depth > 0) {
        return g_real.HcclAllReduce(sendBuf, recvBuf, count, dataType, op, comm, stream);
    }
    ReentryGuard guard;
    int32_t dev = -1, rid = -1;
    uint64_t ts = 0;
    pre_launch(stream, &dev, &ts, &rid);
    int rc = g_real.HcclAllReduce(sendBuf, recvBuf, count, dataType, op, comm, stream);
    post_launch(LAUNCH_HCCL, stream, comm, rc, dev, ts, rid);
    return rc;
}

__attribute__((visibility("default")))
int HcclAllGather(void* sendBuf, void* recvBuf, uint64_t sendCount, int dataType,
                  void* comm, void* stream) {
    ensure_cann();
    ensure_hccl();
    if (!g_real.HcclAllGather) return -1;
    if (g_reentry_depth > 0) {
        return g_real.HcclAllGather(sendBuf, recvBuf, sendCount, dataType, comm, stream);
    }
    ReentryGuard guard;
    int32_t dev = -1, rid = -1;
    uint64_t ts = 0;
    pre_launch(stream, &dev, &ts, &rid);
    int rc = g_real.HcclAllGather(sendBuf, recvBuf, sendCount, dataType, comm, stream);
    post_launch(LAUNCH_HCCL, stream, comm, rc, dev, ts, rid);
    return rc;
}

__attribute__((visibility("default")))
int HcclReduceScatter(void* sendBuf, void* recvBuf, uint64_t recvCount, int dataType,
                      int op, void* comm, void* stream) {
    ensure_cann();
    ensure_hccl();
    if (!g_real.HcclReduceScatter) return -1;
    if (g_reentry_depth > 0) {
        return g_real.HcclReduceScatter(sendBuf, recvBuf, recvCount, dataType, op, comm, stream);
    }
    ReentryGuard guard;
    int32_t dev = -1, rid = -1;
    uint64_t ts = 0;
    pre_launch(stream, &dev, &ts, &rid);
    int rc = g_real.HcclReduceScatter(sendBuf, recvBuf, recvCount, dataType, op, comm, stream);
    post_launch(LAUNCH_HCCL, stream, comm, rc, dev, ts, rid);
    return rc;
}

__attribute__((visibility("default")))
int HcclBroadcast(void* buf, uint64_t count, int dataType, uint32_t root,
                  void* comm, void* stream) {
    ensure_cann();
    ensure_hccl();
    if (!g_real.HcclBroadcast) return -1;
    if (g_reentry_depth > 0) {
        return g_real.HcclBroadcast(buf, count, dataType, root, comm, stream);
    }
    ReentryGuard guard;
    int32_t dev = -1, rid = -1;
    uint64_t ts = 0;
    pre_launch(stream, &dev, &ts, &rid);
    int rc = g_real.HcclBroadcast(buf, count, dataType, root, comm, stream);
    post_launch(LAUNCH_HCCL, stream, comm, rc, dev, ts, rid);
    return rc;
}

__attribute__((visibility("default")))
int HcclAlltoAll(const void* sendBuf, uint64_t sendCount, int sendType,
                 const void* recvBuf, uint64_t recvCount, int recvType,
                 void* comm, void* stream) {
    ensure_cann();
    ensure_hccl();
    if (!g_real.HcclAlltoAll) return -1;
    if (g_reentry_depth > 0) {
        return g_real.HcclAlltoAll(sendBuf, sendCount, sendType, recvBuf, recvCount, recvType, comm, stream);
    }
    ReentryGuard guard;
    int32_t dev = -1, rid = -1;
    uint64_t ts = 0;
    pre_launch(stream, &dev, &ts, &rid);
    int rc = g_real.HcclAlltoAll(sendBuf, sendCount, sendType, recvBuf, recvCount, recvType, comm, stream);
    post_launch(LAUNCH_HCCL, stream, comm, rc, dev, ts, rid);
    return rc;
}

// --- Stream & Device Synchronization hooks ---

__attribute__((visibility("default")))
int rtStreamSynchronize(void* stm) {
    ensure_cann();
    if (!g_real.rtStreamSynchronize) return -1;
    if (g_reentry_depth > 0) return g_real.rtStreamSynchronize(stm);
    ReentryGuard guard;
    PendingSyncInfo info = pre_stream_sync(stm);
    int rc = g_real.rtStreamSynchronize(stm);
    post_stream_sync(stm, info, rc, SYNC_NORMAL);
    return rc;
}

__attribute__((visibility("default")))
int rtStreamSynchronizeWithTimeout(void* stm, int32_t timeout) {
    ensure_cann();
    if (!g_real.rtStreamSynchronizeWithTimeout) return -1;
    if (g_reentry_depth > 0) return g_real.rtStreamSynchronizeWithTimeout(stm, timeout);
    ReentryGuard guard;
    // Cap unbounded timeouts while referee is active to prevent hangs.
    int32_t bounded = (g_sock_fd >= 0 && (timeout < 0 || timeout > g_sync_timeout_ms)) ? g_sync_timeout_ms : timeout;
    PendingSyncInfo info = pre_stream_sync(stm);
    int rc = g_real.rtStreamSynchronizeWithTimeout(stm, bounded);
    post_stream_sync(stm, info, rc, SYNC_NORMAL);
    return rc;
}

__attribute__((visibility("default")))
int aclrtSynchronizeStream(void* stream) {
    ensure_cann();
    if (!g_real.aclrtSynchronizeStream) return -1;
    if (g_reentry_depth > 0) return g_real.aclrtSynchronizeStream(stream);
    ReentryGuard guard;
    PendingSyncInfo info = pre_stream_sync(stream);
    int rc = g_real.aclrtSynchronizeStream(stream);
    post_stream_sync(stream, info, rc, SYNC_NORMAL);
    return rc;
}

__attribute__((visibility("default")))
int aclrtSynchronizeStreamWithTimeout(void* stream, int32_t timeout) {
    ensure_cann();
    if (!g_real.aclrtSynchronizeStreamWithTimeout) return -1;
    if (g_reentry_depth > 0) return g_real.aclrtSynchronizeStreamWithTimeout(stream, timeout);
    ReentryGuard guard;
    int32_t bounded = (g_sock_fd >= 0 && (timeout < 0 || timeout > g_sync_timeout_ms)) ? g_sync_timeout_ms : timeout;
    PendingSyncInfo info = pre_stream_sync(stream);
    int rc = g_real.aclrtSynchronizeStreamWithTimeout(stream, bounded);
    post_stream_sync(stream, info, rc, SYNC_NORMAL);
    return rc;
}

__attribute__((visibility("default")))
int rtDeviceSynchronize(void) {
    ensure_cann();
    if (!g_real.rtDeviceSynchronize) return -1;
    if (g_reentry_depth > 0) return g_real.rtDeviceSynchronize();
    ReentryGuard guard;
    auto batch = pre_device_sync(current_device_id());
    int rc = g_real.rtDeviceSynchronize();
    for (const auto& item : batch) post_stream_sync(item.first, item.second, rc, SYNC_DEVICE);
    return rc;
}

__attribute__((visibility("default")))
int rtDeviceSynchronizeWithTimeout(int32_t timeout) {
    ensure_cann();
    if (!g_real.rtDeviceSynchronizeWithTimeout) return -1;
    if (g_reentry_depth > 0) return g_real.rtDeviceSynchronizeWithTimeout(timeout);
    ReentryGuard guard;
    int32_t bounded = (g_sock_fd >= 0 && (timeout < 0 || timeout > g_sync_timeout_ms)) ? g_sync_timeout_ms : timeout;
    auto batch = pre_device_sync(current_device_id());
    int rc = g_real.rtDeviceSynchronizeWithTimeout(bounded);
    for (const auto& item : batch) post_stream_sync(item.first, item.second, rc, SYNC_DEVICE);
    return rc;
}

__attribute__((visibility("default")))
int aclrtSynchronizeDevice(void) {
    ensure_cann();
    if (!g_real.aclrtSynchronizeDevice) return -1;
    if (g_reentry_depth > 0) return g_real.aclrtSynchronizeDevice();
    ReentryGuard guard;
    auto batch = pre_device_sync(current_device_id());
    int rc = g_real.aclrtSynchronizeDevice();
    for (const auto& item : batch) post_stream_sync(item.first, item.second, rc, SYNC_DEVICE);
    return rc;
}

__attribute__((visibility("default")))
int aclrtSynchronizeDeviceWithTimeout(int32_t timeout) {
    ensure_cann();
    if (!g_real.aclrtSynchronizeDeviceWithTimeout) return -1;
    if (g_reentry_depth > 0) return g_real.aclrtSynchronizeDeviceWithTimeout(timeout);
    ReentryGuard guard;
    int32_t bounded = (g_sock_fd >= 0 && (timeout < 0 || timeout > g_sync_timeout_ms)) ? g_sync_timeout_ms : timeout;
    auto batch = pre_device_sync(current_device_id());
    int rc = g_real.aclrtSynchronizeDeviceWithTimeout(bounded);
    for (const auto& item : batch) post_stream_sync(item.first, item.second, rc, SYNC_DEVICE);
    return rc;
}

// --- Stream destroy & Device reset cleanup hooks ---

__attribute__((visibility("default")))
int rtStreamDestroy(void* stm) {
    ensure_cann();
    if (!g_real.rtStreamDestroy) return -1;
    if (g_reentry_depth > 0) return g_real.rtStreamDestroy(stm);
    ReentryGuard guard;
    cleanup_stream_entry(stm);
    return g_real.rtStreamDestroy(stm);
}

__attribute__((visibility("default")))
int aclrtDestroyStream(void* stream) {
    ensure_cann();
    if (!g_real.aclrtDestroyStream) return -1;
    if (g_reentry_depth > 0) return g_real.aclrtDestroyStream(stream);
    ReentryGuard guard;
    cleanup_stream_entry(stream);
    return g_real.aclrtDestroyStream(stream);
}

__attribute__((visibility("default")))
int rtDeviceReset(int32_t devId) {
    ensure_cann();
    if (!g_real.rtDeviceReset) return -1;
    if (g_reentry_depth > 0) return g_real.rtDeviceReset(devId);
    ReentryGuard guard;
    drop_device_entries(devId);
    return g_real.rtDeviceReset(devId);
}

__attribute__((visibility("default")))
int aclrtResetDevice(int32_t deviceId) {
    ensure_cann();
    if (!g_real.aclrtResetDevice) return -1;
    if (g_reentry_depth > 0) return g_real.aclrtResetDevice(deviceId);
    ReentryGuard guard;
    drop_device_entries(deviceId);
    return g_real.aclrtResetDevice(deviceId);
}

__attribute__((visibility("default")))
int aclrtResetDeviceForce(int32_t deviceId) {
    ensure_cann();
    if (!g_real.aclrtResetDeviceForce) return -1;
    if (g_reentry_depth > 0) return g_real.aclrtResetDeviceForce(deviceId);
    ReentryGuard guard;
    drop_device_entries(deviceId);
    return g_real.aclrtResetDeviceForce(deviceId);
}

}  // extern "C"
