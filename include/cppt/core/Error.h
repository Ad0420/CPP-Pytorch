#pragma once
// Boundary validation for the core layer. The rule: no exceptions on the hot
// path; validate only at the API boundary. CPPT_CHECK throws (consistent with
// Allocator, which throws std::bad_alloc) so misuse fails loudly at the cold
// API boundary; never place it inside a kernel inner loop.
#include <stdexcept>
#include <string>

namespace cppt::detail {

[[noreturn]] inline void throw_check(const char* cond, const char* file, int line,
                                     const std::string& msg) {
    throw std::runtime_error("cppt: check failed (" + std::string(cond) + ") at " +
                             file + ":" + std::to_string(line) + ": " + msg);
}

}  // namespace cppt::detail

#define CPPT_CHECK(cond, msg)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            ::cppt::detail::throw_check(#cond, __FILE__, __LINE__, (msg));      \
        }                                                                      \
    } while (0)
