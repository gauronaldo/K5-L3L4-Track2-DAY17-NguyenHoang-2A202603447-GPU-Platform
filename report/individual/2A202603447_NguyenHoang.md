# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Nguyễn Hoàng
- MSSV: 2A202603447
- Lớp: AI20K · K5 · L3/L4 · Track 2 · Day17
- Email: _(điền email LMS)_
- Link repo bài nộp: https://github.com/gauronaldo/K5-L3L4-Track2-DAY17-NguyenHoang-2A202603447-GPU-Platform
- Ngày học Day17 theo lịch lớp: _(điền theo lịch lớp)_ · ngày thực hiện các phép đo: 2026-12-01
- Môi trường S1 và laptop S2: cùng một máy Windows 11 Pro, AMD Ryzen 5 7500F (6C/12T), **NVIDIA GeForce RTX 4060 8 GB** (driver 580.88), Python 3.11.9, PyTorch 2.14.1+cu126 trong `.venv` ([env.json](../../results/env.json), [local.json](../../results/local.json)).
- Nguồn S1: **số đo GPU của chính tôi** trên GPU local. Không dùng fixture.

## 2. Tóm tắt cách làm

1. **CP1:** tạo `submission/student.txt`; máy đã có driver NVIDIA nhưng PyTorch toàn cục là bản `+cpu`, nên tôi tạo `.venv` và cài wheel `cu126`, kiểm từng bậc (driver → wheel → runtime → kernel) trong [STACK.md](../../submission/s1/STACK.md).
2. **CP2 (S1):** profile baseline trước → thấy GPU rảnh ~60 % mỗi step vì batch quá nhỏ, inference bị PIL chặn → sửa từng thứ một qua 7 tag, giữ cả các tag làm chậm đi để giải thích.
3. **CP3 (S2):** viết và commit dự đoán cho n = 8 trước khi đo; chạy matrix trên starter để thấy lỗi; sửa `demo_spawn`, `run_processes`, `run_async`; đo lại 12/12 ô và đường scaling W1, fit Amdahl.
4. **CP4 (S2):** sửa hai lỗi shard; viết `policy_queue`, chọn tham số trên 60 seed tự sinh × 4 mức cold start (không chỉnh theo seed công khai), so với policy CPU.
5. **CP5 (S3):** chọn đúng ứng dụng phân loại kiện LogiX-VN để dùng lại model ở ①; đo thêm đường latency theo batch và cold start toàn process trên chính model đó; sizing 3 tầng, 4 manifest, so sánh GPU vs CPU-only có điểm hòa vốn.

Đã hoàn thành CP1–CP5. Giới hạn bằng chứng: chỉ có một lớp GPU (RTX 4060), không đo trên L4 thật; số X của tầng ingest/preprocess ở S3 là giả định chưa đo trên ảnh camera thật; giá cloud là giả định.

## 3. Kết quả và bằng chứng

### S1 — GPU

- Phân tích: [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md); export: [results/s1.json](../../results/s1.json) (tag **`train_fp32`**).
- Profile: [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) — chờ dữ liệu 3.8 ms, move + compute 16.3 ms mỗi step.
- Raw benchmark: `results/s1/bench_<tag>.json` cho các tag `baseline`, `workers4`, `gpu_preproc`, `nosync`, `batch`, `amp`, `b128`, `train_fp32`; mỗi tag có một commit `S1: ...` chứa đúng `pipeline.py` đã tạo ra số đo.

| | Baseline | `train_fp32` (export) | Speed-up |
|---|---:|---:|---:|
| Train img/s | 1031 | 3933 | 3.81× |
| Infer img/s | 2654 | 37 728 | 14.22× |
| p95 / batch | 3.83 ms (batch 16) | 6.96 ms (batch 256) | — |
| Loss tail | 1.868 | 1.636 | tốt hơn |
| Agreement | 1.000 | 0.998 | ≥ 0.98 |

Thay đổi **không giúp ích**: `workers4` (train 0.48×, infer 0.07×, cold start 10.5 s) vì DataLoader trên Windows spawn lại 4 process import torch ở mỗi lần duyệt loader; và AMP cho **train** (3486 → 2463 img/s) vì thêm kernel cast/GradScaler khi kernel đã nhỏ. Cả hai được giải thích bằng số trong OPTIMISE.

### S2 — Cụm worker

- [Dự đoán ban đầu](../../submission/s2/predictions.yaml), commit `f6ee6f2` — **trước** mọi lần chạy matrix (lần đầu ở commit `83f67a8`).
- [FINDINGS.md](../../submission/s2/FINDINGS.md), [results/s2.json](../../results/s2.json).
- Spawn: `python run.py s2 spawn` chạy sạch (commit `1d1b472`).
- Matrix 12/12 ô: [matrix.json](../../results/s2/matrix.json); 6/9 dự đoán đúng hoặc gần đúng, các ô sai được giải thích (chi phí spawn trên Windows, hashlib nhả GIL).
- Scaling W1: [scale_w1_processes.json](../../results/s2/scale_w1_processes.json), S(8) = 2.54, **Amdahl s ≈ 0.30**.
- Shard: [shard.json](../../results/s2/shard.json), 6000 kiện đúng một lần, imbalance 1.02×.
- Autoscale: [cpu](../../results/s2/autoscale_cpu_sim.json) p95 chờ 141 s, cost 24 850; [queue](../../results/s2/autoscale_queue_sim.json) p95 chờ 1 s, cost 395.

### S3 — Thiết kế scale

- Ứng dụng: phân loại ảnh kiện hàng LogiX-VN ở 100 hub, λ peak 3000 ảnh/s, SLO p95 200 ms.
- [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md) — tám câu hỏi theo đúng mục 1–8 trong file.
- Manifest: [classifier.yaml](../../submission/s3/manifests/classifier.yaml), [autoscaling.yaml](../../submission/s3/manifests/autoscaling.yaml), [gpu-time-slicing.yaml](../../submission/s3/manifests/gpu-time-slicing.yaml), [kueue-quota.yaml](../../submission/s3/manifests/kueue-quota.yaml).
- Bằng chứng tự đo cho S3: [serve_curve.json](../../submission/s3/evidence/serve_curve.json) (latency theo batch, GPU fp16 và CPU fp32), [cold_start.json](../../submission/s3/evidence/cold_start.json) (cold start toàn process 3.57 s), kèm script chạy lại.
- `python run.py s3 check`: 22/22.

### Bonus

- **Verification ladder trên GPU local** ([STACK.md](../../submission/s1/STACK.md), mục cuối): tôi tự cài PyTorch bản CUDA trong `.venv` và kiểm 5 bậc. Driver đã có sẵn trên máy, tôi không tự cài driver/CUDA toolkit, nên chỉ đáp ứng một phần tiêu chí này.
- Không làm YOLOX, gloo, Ray hay Python 3.14t.

## 4. Quyết định kỹ thuật

- **Tách độ chính xác theo pha (S1, commit `1023e20`):** fp16 cho inference (17 409 → 37 665 img/s) nhưng train giữ fp32 vì AMP làm train chậm 29 % ở batch 64. Một tag `b128` thử cứu AMP bằng batch lớn hơn cũng không đủ.
- **Đo lại toàn bộ S1 (commit `ddaa28e`):** lượt đầu bị một game dùng chung GPU (~60 %); dấu hiệu là `b128` chậm hơn `amp` ở inference dù code inference giống hệt. Tôi tắt game, đo lại từng tag với đúng `pipeline.py` của commit đó.
- **Policy hàng đợi (S2, commit `919cf24`):** đếm worker đang khởi động là đã mua, xả backlog trong ~½ cold start, giảm chậm theo cửa sổ tỉ lệ với cold start. Tham số chọn trên 240 cấu hình không công khai: B rẻ hơn CPU ở 240/240, trung vị 0.14×.
- **S3: định cỡ tầng GPU theo độ sẵn sàng, không theo throughput.** Một L4 đủ cho cả 100 hub, nên tôi dùng ρ = 0.35 (N+1 qua 2 zone) và chia phần GPU dư bằng time-slicing cho retrain qua Kueue; đồng thời chỉ ra CPU-only rẻ hơn ở tải hiện tại, hòa vốn ở ~3600 rps trung bình.

**Một con số tôi bảo vệ được:** `X_gpu_img_s = 37 728 img/s` trong [results/s1.json](../../results/s1.json). Đây là số ảnh/giây end-to-end của pass inference thứ hai trong `bench.py` (2000 ảnh test, batch 256, fp16 channels_last, có `synchronize` trước mỗi lần đọc đồng hồ), đo trên RTX 4060. Nó thay đổi theo batch: batch 32 chỉ ~10.8k img/s vì latency gần như cố định ~3 ms bất kể batch ≤ 64 (launch-bound); batch 256 gấp đôi batch 128 về thời gian nên bão hòa ~37k. Chuyển sang fp32 thì còn ~17.4k (tag `batch`). Đó là lý do ở S3 tôi không dùng thẳng 37 728 mà lấy 8000 rps/replica từ đường đo ở batch 32.

## 5. Khó khăn và cách xử lý

| Vấn đề | Dấu hiệu | Xử lý | Kiểm lại |
|---|---|---|---|
| PyTorch toàn cục là `+cpu` | `torch.cuda.is_available() = False` dù `nvidia-smi` thấy GPU | `.venv` + wheel `cu126` | `check env`: ✓ GPU visible, capability (8, 9) |
| GPU bị game dùng chung | baseline 648 img/s rồi 1031 img/s; `b128` chậm hơn `amp` ở inference dù code giống hệt; `nvidia-smi` 61 % khi tôi không chạy gì | tắt game, đo lại mọi tag theo commit | `nvidia-smi` ~8 % trước lượt đo lại; các tag cùng code inference cho số gần nhau (37 665 / 37 475 / 37 728) |
| Tải CIFAR-10 chậm (~170 MB) | `s1 data` chạy hơn 10 phút | chờ chạy xong, không đổi file | `data/cifar10k.npz` 34 MB |
| Starter S2 lỗi có chủ đích | `BrokenProcessPool`, `Can't pickle local object`, shard 2761 trùng / 572 mất | sửa theo nguyên nhân (FINDINGS mục 0) | spawn ✓, matrix 12/12, shard 0/0, imbalance 1.02 |

## 6. Tự đánh giá

| Checkpoint | Trạng thái | Bằng chứng |
|---|---|---|
| CP1 | xong | env.json, local.json |
| CP2 | xong | 7 tag tối ưu hợp lệ, profile, OPTIMISE, STACK |
| CP3 | xong | dự đoán commit trước, matrix 12/12, scaling, Amdahl |
| CP4 | xong | shard đúng, hai policy, s2.json |
| CP5 | xong | design.yaml, DESIGN.md, 4 manifest, s3 check 22/22 |

- `python run.py status`: 14/14. `python run.py grade`: **67/67 điểm script ước tính** ([score_public.json](../../results/score_public.json)); ngưỡng GPU chưa hiệu chuẩn nên đây chỉ là tự kiểm. 33 điểm TA và vấn đáp chưa chấm. Không có cảnh báo FROZEN; `pytest tests`: 11 passed.
- Điểm yếu tự thấy: số liệu preprocess/ingest ở S3 là giả định; chưa chạy `autoscale --live`; chỉ đo một lần mỗi tag S1 nên chênh lệch < 15 % không được tôi coi là kết luận.
- **Công cụ AI:** dùng Claude để hỏi khái niệm (GIL, spawn, KEDA/Kueue), đọc thông báo lỗi và gợi ý cách viết một số đoạn code. Mọi số đo do lệnh trong repo tạo ra trên máy tôi; tôi đã chạy lại và đối chiếu các con số trong bài với file kết quả.

## 7. Tài liệu tham khảo

- CIFAR-10: Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009 (tải qua torchvision, `lab/s1/prepare_data.py`).
- PyTorch docs: [CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html), [Automatic Mixed Precision](https://pytorch.org/docs/stable/amp.html), [torch.profiler](https://pytorch.org/docs/stable/profiler.html).
- Python docs: [multiprocessing — start methods](https://docs.python.org/3/library/multiprocessing.html#contexts-and-start-methods), [hashlib](https://docs.python.org/3/library/hashlib.html) (nhả GIL với dữ liệu > 2047 byte).
- NVIDIA: [CUDA Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/), [GPU Operator — time-slicing](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html).
- [KEDA scalers](https://keda.sh/docs/latest/scalers/) (Prometheus, Redis Streams), [Kueue concepts](https://kueue.sigs.k8s.io/docs/concepts/) (ClusterQueue, cohort, borrowing).
- Không dùng code bên ngoài ngoài các thư viện trên.
