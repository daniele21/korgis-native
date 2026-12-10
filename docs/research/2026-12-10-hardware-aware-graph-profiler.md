# Hardware-aware graph profiling — Wave 4 revised plan

Status: implementation first pass, awaiting native build and physical evidence. Keep phase-aware cache D + validated Wave 3B resident bitmap as reference; no production graph changes. Wave 4A results not yet supplied.

## 4B: empirical device capability profile

Run `scripts/run-m6-capability.py` with `--quiet-host`. Standalone bounded Metal/Objective-C probe; ~256 MiB explicit buffers, 9 samples per workload, fixed working sizes, CPU memcpy, GPU copy, synthetic FP32 FMA, GPU workloads with one concurrent CPU copy worker, empty submit+wait, optional read-only 192 MiB logical pread across a model. Inventory available Metal counter sets and sampling boundaries, physical memory and recommended working set; discover installed Instruments templates. No root requirement, no disk writes to model, no inference concurrently. Host guard: normal pressure, <=64 MiB swap growth; qualification still requires zero growth.

Logical byte rates are not physical DRAM/SSD throughput, and FMA operation estimates are not tensor peak. CPU/GPU concurrent workload includes launch/join and cache effects. Need follow-up calibrated Qwen-shaped quantized kernels, multiple working sizes, CPU worker scaling and actual counter samples when available. Do not treat recommendedMaxWorkingSetSize as available memory.

## 4C: semantic graph tracing v1

`scripts/run-graph-resource-profile.py`: build from exactly the Wave 3B profiled source and compare to the validated bitmap binary. 16-token parity canaries and balanced 256-token pairs. Preserve original graph, kernel choice, cache policy, every command-buffer wait. Bounded native event buffer, dump at normal exit. No inserted profiling synchronization. Position and layer context plus host wall intervals:
- input staging, PLE, HC attention, GDN/full attention, HC FFN, MoE, layer flush, output projection, output drain, logits read.
- nested router/combine encoding, streamed MoE, expert batch preparation, pread dispatch/join, resident and missing callbacks, synchronize and in-flight protection.
- wrapper wait entry/exit, status immediately before wait, GPUStartTime/GPUEndTime (host mach seconds; only available on completed buffers). Wait label is drain reason, not submission/producer attribution.

Trace TSV includes timebase and bracketed mach/realtime anchor pairs. No per-event I/O during generation; trace buffer/signposts still change workload. CPU spans are host wall time (including blocked time), not CPU execution. GPU CB timestamps may cover multiple stages. Overlap is temporal, not proof of dependency or physical saturation. Worker activity is aggregate at the caller; exact per-thread scheduling comes from system trace. Native trace does not cover every raw wait; report coverage against Wave 1 counter. Successful trace must cover all expected decode positions, no dropped events, parity and original ordered victim hash/counters.

`scripts/export-graph-timeline.py`: Chrome trace JSON and per-stage overlap JSON, with union of observed GPU CB intervals and wrapper waits, GPU clock consistency checks, position selection. Missing resource values are null, never 0. No automatic claim of idle GPU or bandwidth saturation. Use native TSV as ground truth.

`scripts/capture-graph-instruments.py`: separate guarded replay of the exact verified diagnostic binary/config, operator-selected installed Xcode Instruments template, native semantic spans plus .trace and XML TOC. Prefer a template containing Metal System Trace, thread scheduling, and os_signpost (custom template if necessary). Template inventory and exported TOC are required before designing counter importers; no assumed table names. If capture is interrupted, inspect possible remaining ds4 process list; only launched recording process group is stopped automatically. Instrumentation is a diagnostic cohort, not benchmark qualification.

References: Apple [GPUStartTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime), [counter support](https://developer.apple.com/documentation/metal/confirming-which-counters-and-counter-sets-a-gpu-supports), [sampling](https://developer.apple.com/documentation/metal/sampling-gpu-data-into-counter-sample-buffers), [signposts](https://developer.apple.com/documentation/os/recording-performance-data), [Metal tools](https://developer.apple.com/metal/tools/).

## 4D: resource correlation and critical path (pending physical evidence)

Per stage record model position, layer, phase, actual start/end, producer/consumer IDs when instrumented, CPU runnable/running/wait, per-core class residency, GPU actual kernel intervals and available occupancy/limiter counters, measured DRAM bytes/s, memory occupancy/pressure, physical disk I/O, logical expert reads, clock/power windows. Track each metric's source, scope, units, clock uncertainty, overlap coverage, sampling granularity and availability. No interpolation of 1s powermetrics samples into microsecond kernels as if directly observed. Distinguish logical bytes from physical traffic and hardware activity from saturation. Compare matched stage/shape across slow and fast regimes; don't mix prefill and decode. Use hardware microbenchmarks as empirical reference ranges, not hard ceilings. First establish actual dependency edges; then compute critical path and safe overlap opportunities. Unknowns block decisions on that resource, not entire workflow.

## 4E: redesign gates

Choose one intervention per experiment based on measured critical-path or resource contention evidence. Preserve numerical parity and explicit buffer lifetime safety. Maintain unprofiled control, balanced order, workload traces and memory guards. Final qualification median >=20 tok/s, minimum >=18, CV <10%, 20 comparable runs, no swap growth, broader prompts/context and server validation. No main merge until gate. Current code is experimental; native compile and all measurements remain to be run on M6.
