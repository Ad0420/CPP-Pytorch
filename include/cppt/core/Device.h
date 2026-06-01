#pragma once
// FROZEN — interface owned by Orchestrator. Do not modify; file a change request.
#include <cstdint>

namespace cppt {

enum class DeviceType : uint8_t {
    CPU   = 0,
    Metal = 1,
};

struct Device {
    DeviceType type{DeviceType::CPU};
    int8_t     index{0};

    bool operator==(const Device&) const = default;

    static constexpr Device cpu(int8_t idx = 0)   { return {DeviceType::CPU,   idx}; }
    static constexpr Device metal(int8_t idx = 0) { return {DeviceType::Metal, idx}; }

    bool is_cpu()   const { return type == DeviceType::CPU;   }
    bool is_metal() const { return type == DeviceType::Metal; }
};

} // namespace cppt