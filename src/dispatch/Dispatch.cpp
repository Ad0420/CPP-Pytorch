#include "cppt/dispatch/Dispatch.h"

namespace cppt::dispatch {

namespace {

constexpr int kNumDevices = 2;  // CPU, Metal
constexpr int kNumOps = static_cast<int>(OpId::Count);

std::array<std::array<Kernel, kNumOps>, kNumDevices> g_kernels{};
std::array<GemmKernel, kNumDevices> g_gemm{};

int index_of(DeviceType device) { return static_cast<int>(device); }

}  // namespace

void register_kernel(DeviceType device, OpId op, Kernel fn) {
    g_kernels[static_cast<size_t>(index_of(device))][static_cast<size_t>(op)] = fn;
}

void register_gemm(DeviceType device, GemmKernel fn) {
    g_gemm[static_cast<size_t>(index_of(device))] = fn;
}

Kernel kernel_for(DeviceType device, OpId op) {
    Kernel fn = g_kernels[static_cast<size_t>(index_of(device))][static_cast<size_t>(op)];
    CPPT_CHECK(fn != nullptr, "dispatch: no kernel registered for this device/op");
    return fn;
}

GemmKernel gemm_for(DeviceType device) {
    GemmKernel fn = g_gemm[static_cast<size_t>(index_of(device))];
    CPPT_CHECK(fn != nullptr, "dispatch: no gemm kernel registered for this device");
    return fn;
}

}  // namespace cppt::dispatch
