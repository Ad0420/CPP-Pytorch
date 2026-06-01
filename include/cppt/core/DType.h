#pragma once
// FROZEN — interface owned by Orchestrator. Do not modify; file a change request.
#include <cstdint>
#include <string_view>

namespace cppt {

enum class DType : uint8_t {
    Float32  = 0,
    Float16  = 1,
    BFloat16 = 2,
    Int32    = 3,
    Int64    = 4,
    Bool     = 5,
};

constexpr size_t itemsize(DType dt) {
    switch (dt) {
        case DType::Float32:  return 4;
        case DType::Float16:  return 2;
        case DType::BFloat16: return 2;
        case DType::Int32:    return 4;
        case DType::Int64:    return 8;
        case DType::Bool:     return 1;
    }
    return 0;
}

constexpr std::string_view dtype_name(DType dt) {
    switch (dt) {
        case DType::Float32:  return "float32";
        case DType::Float16:  return "float16";
        case DType::BFloat16: return "bfloat16";
        case DType::Int32:    return "int32";
        case DType::Int64:    return "int64";
        case DType::Bool:     return "bool";
    }
    return "unknown";
}

} // namespace cppt