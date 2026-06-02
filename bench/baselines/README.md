# Benchmark baselines

Stored Google Benchmark JSON used by `scripts/check_regression.py` to detect
slowdowns. One file per device/config:

- `cpu.json` — M1 Pro CPU baseline.

Update a baseline after an intended, verified speedup:

```
cmake --build build --target cppt_bench -j
build/bench/cppt_bench --benchmark_format=json \
    --benchmark_out=build/bench_results/latest.json \
    --benchmark_repetitions=20 --benchmark_report_aggregates_only=true
python scripts/check_regression.py \
    --results build/bench_results/latest.json \
    --baseline bench/baselines/cpu.json --update
```

Record the machine state when you update: model, macOS version, whether on AC
power, and that the run was not on E-cores under load. P-core vs E-core
scheduling is the dominant source of variance on Apple Silicon.
