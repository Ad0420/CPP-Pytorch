add_executable(cppt_bench
    elementwise_bench.cpp
)

target_link_libraries(cppt_bench PRIVATE
    benchmark::benchmark_main
    cppt_impl
)

# Output benchmark JSON to build/bench_results/ by default.
add_custom_target(run_bench
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/bench_results
    COMMAND cppt_bench
        --benchmark_out=${CMAKE_BINARY_DIR}/bench_results/latest.json
        --benchmark_out_format=json
        --benchmark_repetitions=20
        --benchmark_min_warmup_time=0.5
        --benchmark_report_aggregates_only=true
    DEPENDS cppt_bench
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running cppt benchmarks"
)
