"""Summarize measured per-callback latency without ranking unlike model types."""
import csv
import sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8-sig")))
groups = defaultdict(list)
for r in rows:
    groups[tuple(r[k] for k in ("model", "scenario", "host_frames", "oversampling"))].append(r)
print("### Native Core callback benchmarks")
print()
print("Times in µs; lower is better. Speedup = baseline mean / measured mean. "
      "RT factor and deadline misses are measured relative to 48 kHz host callback time. "
      "Hosted CI is noisy and does not model a real DAW/audio thread.")
print()
print("| Model | Scenario | Host buffer | OS factor | Backend | Mean | P50 | P99 | P99.9 | P99.99 | Max | Misses | Speedup |")
print("|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for (model, scenario, frames, scale), group in groups.items():
    # The best established backend of that architecture, including the existing
    # specialized ARM schedules. For Tanh/A1 the generic path is the reference.
    old = [r for r in group if r["backend"] not in ("tiled", "generic-tiled", "pffft")]
    baseline = min(float(r["mean_us"]) for r in old)
    for r in group:
        values = [model, scenario, frames, f"{scale}x", r["backend"]]
        values += [f"{float(r[k]):.2f}" for k in ("mean_us", "p50_us", "p99_us", "p99_9_us", "p99_99_us", "max_us")]
        values += [r["deadline_misses"], f'{baseline/float(r["mean_us"]):.2f}x']
        print("| " + " | ".join(values) + " |")
