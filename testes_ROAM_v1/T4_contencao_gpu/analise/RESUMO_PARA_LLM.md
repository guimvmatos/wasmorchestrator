# Context pack: live re-placement of DNN inference when an edge GPU is taken

Purpose of this file: give another model everything it needs to reason about the experiments and the data files next to it, without access to the authors' conversation. All numbers below were measured on real hardware between 2026-11-11 and 2026-11-16. Nothing is simulated except where marked "emulated (netem)". Anything marked "hypothesis" is NOT confirmed.

## 1. The system (name in the paper draft: ROAM; earlier drafts: "Kerf")
- DNN inference is split into **operator kernels compiled once to WebAssembly components**. GPU kernels are **WebGPU compute shaders called through `wasi:webgpu`**; CPU kernels are C compiled with wasi-sdk (128-bit SIMD, 1 thread). No native ML library inside the components; the only native code on a node is the host runtime (Wasmtime + wgpu, Vulkan backend).
- A node agent (`sys`) composes the kernels a model segment needs into one component (a **group**) and runs it. A **routing table** maps contiguous step ranges of a model to groups (`ip:port`). The **cut/placement is routing state**.
- Changing placement is a **two-phase update**: *prepare* (every node checks/composes the group for its new range; traffic continues on the old routes) then *commit* (new routes written with a new **version**). The entry point stamps each request with the current version; every group routes that request by the stamped version (history of 32 versions). In-flight requests finish on the placement they started under. No barrier, no pause, no second pipeline (same pattern as per-packet consistent updates, Reitblatt et al., SIGCOMM 2012).
- Model used in all migration tests: **ResNet-18 with fused Conv+BN(+ReLU) ("R18F", model_id 6), 40 steps**, input 224×224 fp32 (602 KB), batch 1. Valid single-tensor cut points (after step k): 1,2,5,6,9,10,14,15,18,19,23,24,27,28,32,33,36,37,38,39. Tensor crossing a cut after step 10 / 19 / 28 = 802 / 401 / 200 KB. Correct answer for the test image: top-1 class 530.

## 2. Devices
| Name in data | Role | CPU | GPU / accelerator | Notes |
| --- | --- | --- | --- | --- |
| peach (`200.18.102.33`, hostname LERIS) | edge server; runs inference A, the priority app, controller, handler | Intel Core hybrid (P-cores pinned: 0,2,4,6,12,14) | **NVIDIA T1000** (clock locked 2100 MHz, runs ~1890 under load); **Intel UHD integrated GPU** (another vendor, Mesa ANV, selected with `VK_ICD_FILENAMES`) | Ubuntu 24.04; local CPU group used as a CPU target |
| notebook (`200.18.102.19`, wired LAN) | remote node B | laptop CPU | **NVIDIA RTX 4050** (locked 3105/8001 MHz) | same /24 as peach; runs its own `sys` |
| luigi (`200.18.102.25`) | client | x86 | none used | closed-loop client; its clock is ~23.17–23.19 s behind peach (estimated from latency jumps) |
| (earlier tests) mario, intrig (2× Xeon 6526Y AVX-512 + NVIDIA L40S), jambu (AMD EPYC 7313 AVX2), BF3 (BlueField-3 DPU, 16× Cortex-A78AE) | portability / live re-placement tests | | | site 2 = Unicamp; site 1 = UFSCar lab |
CPU governors set to `performance` and GPU clocks locked during all measurements.

## 3. Experiment T-MIG ("GPU taken → move the inference")
### 3.1 Scenario (identical for every run)
1. Client on luigi sends R18F requests in a **closed loop** (next request when the reply arrives) to the entry handler on peach. Inference starts entirely on the **T1000**.
2. At ~30 s a **higher-priority application** starts on peach: an independent Python process (`prio_app.py`) that multiplies 1024×1024 fp32 matrices through WebGPU (wgpu-py) on the T1000 in a tight loop (4 matmuls per submission, synchronous readback) for 60 s, then exits. Its throughput is logged every 0.25 s (matmul/s and GFLOP/s).
3. A controller (`tmig_ctl.py`) on peach **detects** the new GPU process from the NVIDIA driver and **re-places** the inference (one of the configurations below). When the app exits, the controller moves everything back to the T1000.
4. Each configuration was run **twice** (rounds r1, r2).

### 3.2 Two controller versions
- **v1** (configs A, B, D, H, L): detection by parsing `nvidia-smi` every 50 ms; sys polled its control socket every 50 ms → detected→committed 57–98 ms.
- **v2** (configs C, E, F, G, I, J, K): detection with the **NVML library every 10 ms**; sys polls its control socket every 1 ms; target placement **prepared in advance (`--prestage`)** so detection only commits → detected→committed **1–3 ms**; the app also logs when its GPU device is created.
- Steady-state metrics (inference latency and app throughput during the 60 s) are not affected by the version; reaction times are.

### 3.3 Configurations (letters used in the paper figure/table)
Steps are R18F steps 1–40. "T1000" = what stays on the taken GPU; "Moved" = where the rest goes.
| Letter | T1000 runs | Moved to | Type |
| --- | --- | --- | --- |
| A | 1–40 (shared with the app) | — | no move (baseline) |
| B | — | RTX 4050 (remote, over LAN): 1–40 | move all, remote GPU (same vendor) |
| C | — | Intel iGPU (same host, other vendor): 1–40 | move all, cross-vendor, same binary |
| D | — | local CPU: 1–40 | move all to CPU |
| E | 1–10 | RTX 4050: 11–40 | partial (tail out) |
| F | 29–40 | RTX 4050: 1–28 | partial (head out) |
| G | 1–19 | RTX 4050: 20–40 | partial (tail out) |
| H | 20–40 | RTX 4050: 1–19 | partial (head out) |
| I | 11–40 | RTX 4050: 1–10 | partial (head out) |
| J | 1–28 | RTX 4050: 29–40 | partial (tail out) |
| K | 1–19 | Intel iGPU: 20–40 | partial (tail out), cross-vendor |
| L | 20–40 | local CPU: 1–19 | partial (head out) |

### 3.4 Definitions
- `inf_during`: client end-to-end latency of requests sent between detection+2 s and the app's exit (closed loop).
- `app_gflops_during`: mean of the app's 0.25-s windows later than commit+2 s. `app_pct_of_alone` = that / 211.5 GFLOP/s (mean of the app alone on the T1000 for 60 s).
- Reaction: `detect_after_app_start` = detection instant − app process start; `detected_to_committed` = commit acknowledged by all sys − detection; `committed_before_app_ready` = instant the app finished its warm-up and started measuring − commit.

### 3.5 References
| Reference | Value |
| --- | --- |
| Inference alone on T1000 | 49.4 ms (median) |
| Inference alone on local CPU (peach, 1 thread) | 1365 ms |
| Inference alone on remote RTX 4050 | 35.3 ms |
| Inference alone on Intel iGPU | 278.4 ms |
| Priority app alone on T1000, 60 s | 211.5 GFLOP/s mean; 100.6 matmul/s in the first 10 s → 96.8 in the last 10 s (the T1000 slows down over a minute even alone: power/thermal) |

### 3.6 Results per configuration (mean of 2 rounds)
| Letter | Inference during (ms) | App GFLOP/s | App % of alone | Detected→committed (ms) | Requests | Wrong |
| --- | --- | --- | --- | --- | --- | --- |
| A | 97.7 | 100.0 | 47 | — | 4000 | 0 |
| B | 36.5 | 191.7 | 91 | 80 (v1) | 6000 | 0 |
| C | 278.0 | 200.9 | 95 | 1 | 3200 | 0 |
| D | 1446.5 | 191.9 | 91 | 78 (v1) | 2800 | 0 |
| E | 61.5 | 149.3 | 71 | 2 | 4800 | 0 |
| F | 54.5 | 142.7 | 67 | 2.5 | 4800 | 0 |
| G | 75.8 | 126.6 | 60 | 2.5 | 4800 | 0 |
| H | 76.2 | 124.2 | 59 | 87 (v1) | 4800 | 0 |
| I | 97.1 | 117.9 | 56 | 3 | 4800 | 0 |
| J | 92.2 | 111.5 | 53 | 3 | 4800 | 0 |
| K | 196.6 | 169.4 | 80 | 2 | 3600 | 0 |
| L | 830.5 | 187.6 | 89 | 77 (v1) | 2900 | 0 |
- Inference latency before the app and after it leaves: 49.7–51.3 ms in every run. Return to the T1000: 0–3 ms (v2), 4–48 ms (v1).
- Rounds agree within ±2 ms (inference) and ±3 GFLOP/s (app), except C (204 vs 197 GFLOP/s).
- 52 000 requests across all T-MIG runs, **0 wrong top-1, 0 lost**.

### 3.7 Reaction (v2 runs, 14 runs)
- Detection happens 247–315 ms after the app's process starts, and **190–280 ms before the app finishes creating its GPU device** (the process becomes visible to the driver when it enumerates adapters). The ~250–300 ms before detection is the app's own start-up (Python, imports); the detector itself polls every 10 ms, but the exact instant the app first touches the driver is not observable.
- Detected→committed: 1–3 ms. The new placement is in force **360–480 ms before the app is ready to compute**, so in no run did the app ever share the GPU with the inference (no app throughput window precedes the commit).

### 3.8 Interpretation (the authors' reading; check it against the data)
1. Not moving (A) halves the app (47%) and doubles inference latency (98 vs 49 ms).
2. Moving everything frees the GPU for the app (91–95%). Inference latency then depends only on the destination: faster remote GPU 36 ms (better than before), Intel iGPU 278 ms, local CPU 1447 ms.
3. With a **faster destination** (RTX 4050), every partial cut (E–J) is worse on both axes than moving everything (B): the part left on the T1000 shares it with the app. More steps moved → better for both.
4. With a **slower destination** (iGPU), the cut is a knob: all → iGPU gives 95% to the app at 278 ms; tail → iGPU gives 80% at 197 ms.
5. For partial cuts, how much the app recovers depends on how often the part left on the T1000 runs (closed-loop client: request rate = 1/latency). Head on local CPU (L) makes inference slow (~1.2 req/s), so the T1000 part rarely runs and the app gets 89%; head on the fast RTX (H) keeps ~13 req/s and the app gets 59%.
6. Hypothesis (not confirmed): the remaining 5–9% gap of "move all" configurations comes from peach CPU load while serving the inference (handler/relay at ~28 req/s for B; 3.6 req/s for C), competing with the app's CPU-side submission; plus the T1000's slowdown over time (5% within the reference minute).

## 4. Earlier results the paper also uses (same system)
- **Same binary everywhere**: a CPU group (24 operators, 2.4 MB, MD5 `1882f0f4…`) assembled once on the AMD EPYC ran unmodified on Intel Xeon (AVX-512) and BlueField-3 Arm; a GPU group (MD5 `03cedf7a…`) ran unmodified on L40S, RTX 4050, T1000 and Intel iGPU; all matched ONNX Runtime outputs. Medians for R18F: L40S 10.0, RTX 4050 24.2, T1000 43.7, Intel iGPU 272.5 ms; CPUs 1903 (Xeon), 2197 (EPYC), 2831 ms (Arm).
- **Live re-placement under traffic**: 118 changes between 2–3 heterogeneous machines (GPU + x86 + Arm) under 4 network conditions; 41 000 classification responses, all correct, including 90 in flight at a commit. Prepare 12–68 ms, commit ~50 ms (v1 sys). Operators missing on a node composed during prepare in 3.1 s (EPYC) / 6.5 s (DPU) with traffic latency unchanged (11.4 ms median).
- **Network cost of a cut** (R18F between T1000 and a CPU node, netem): bytes/bandwidth predicts added latency within −3%/+7% at 10 Mbit/s; round trips per crossing k = 1.7 (persistent connections, busy), 7.2 (connection per crossing), 3.5/6.8/9.5 for 200/401/802 KB after idle (congestion window restart). Ablation with `tcp_slow_start_after_idle=0` NOT done.
- **Price of portability**: on L40S, R18 11.3 ms vs ONNX Runtime CUDA 0.50 ms (19–24× across 4 models); 1-thread CPU 20× (Arm) to 114× (AVX-512) slower than ONNX Runtime. Node memory with full catalog and weights of 5 models: 1.7–1.9 GB.

## 5. Files in this package
| File | Content |
| --- | --- |
| `tmig_per_config_mean.csv` | one row per configuration A–L (mean of 2 rounds) |
| `tmig_per_run.csv` | one row per run (24 runs) with reaction times, inference before/during/after (median, mean, p99), app GFLOP/s and % of alone, requests, wrong |
| `tmig_references.csv` | reference measurements |
| `raw/client_tmig_v1.csv`, `raw/client_tmig_v2.csv` | every request (luigi clock): `timestamp_ms` (reply time), `label`, `request`, `top1`, `e2e_ms`, … |
| `raw/controller_tmig_v1.csv`, `raw/controller_tmig_v2.csv` | controller events per run (peach clock): `t_signal_ms` (detection), `t_committed_ms`, `event` (tomada = taken / liberada = released), `ranges` |
| `raw/priority_app_tmig_v1.csv`, `raw/priority_app_tmig_v2.csv` | app throughput windows (peach clock): `timestamp_ms`, `label`, `matmul_per_s`, `gflops`, `t_proc_start_ms`, `t_gpu_ready_ms`, `t_device_ms` (v2 only) |
| `aggregate_tmig.py` | regenerates the three summary CSVs from `raw/` (client times are shifted by +23 190 ms (v1) / +23 170 ms (v2) to peach's clock) |
Labels: v1 = `C1-off-shared` (A), `C5-full-nb` (B), `C3-full-local` (D), `C4-partial-nb` (H), `C2-partial-local` (L); v2 = `I-full-igpu` (C), `K-tail10-nb` (E), `K-head28-nb` (F), `K-tail19-nb` (G), `K-head10-nb` (I), `K-tail28-nb` (J), `I-tail19-igpu` (K); suffix `-r1`/`-r2` = round. References: `REF-*` labels.

## 6. Limitations to keep in mind
- One model (R18F), batch 1, one closed-loop client, one kind of priority app, one taken GPU (T1000). Two rounds per configuration.
- Detection uses NVIDIA telemetry (NVML) → the taken GPU must be NVIDIA; destinations can be any vendor.
- The remote RTX 4050 is faster than the T1000; cross-vendor evidence comes from the Intel iGPU (C, K).
- Kernels are 19–114× slower than native runtimes (young WebAssembly/WebGPU stack); the mechanism does not depend on kernel speed.
- Client and server clocks differ by ~23 s; alignment is by the latency step at the commit (±~20 ms).
