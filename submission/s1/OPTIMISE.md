# S1 · Tối ưu pipeline trên RTX 4060

GPU: NVIDIA GeForce RTX 4060 (sm_89, 8 GB), driver 580.88, PyTorch 2.14.1+cu126 — xem [STACK.md](STACK.md).
Raw: `results/s1/bench_<tag>.json`, profile: [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json), lượt export: [results/s1.json](../../results/s1.json) = tag **`train_fp32`**.

Quy ước: mỗi tag là **một** commit sửa `lab/s1/pipeline.py`, đo bằng `python run.py s1 bench --tag <tag>`. Các thay đổi cộng dồn theo thứ tự trong bảng. "train" = img/s của 1 epoch 10k ảnh; "infer" = img/s end-to-end của pass 2 (gồm cả loader); p50/p95 là latency **mỗi batch**.

## Bảng tổng hợp (lượt đo trên GPU rảnh)

| Tag | Thay đổi | Train img/s | × | Loss tail | Infer img/s | × | p50 / p95 ms | Batch | Cold s | Agreement |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `baseline` | — | 1031 | 1.00 | 1.868 | 2654 | 1.00 | 2.80 / 3.83 | 16 | 0.11 | 1.000 |
| `workers4` | `NUM_WORKERS` 0 → 4 | 500 | 0.48 | 1.903 | 175 | 0.07 | 3.08 / 4.38 | 16 | **10.52** | 1.000 |
| `gpu_preproc` | bỏ PIL, gửi uint8 32×32, resize + normalize trên GPU | 1267 | 1.23 | 1.843 | 5618 | 2.12 | 2.63 / 3.43 | 16 | 0.14 | 0.995 |
| `nosync` | bỏ `loss.item()` mỗi step | 1328 | 1.29 | 1.841 | 6053 | 2.28 | 2.43 / 3.36 | 16 | 0.13 | 0.997 |
| `batch` | train batch 16 → 64, infer 16 → 256 | 3486 | 3.38 | 1.624 | 17409 | 6.56 | 14.21 / 14.44 | 256 | 0.14 | 0.999 |
| `amp` | autocast fp16 + GradScaler (train), `.half()` (infer), channels_last | 2463 | 2.39 | 1.667 | 37665 | 14.19 | 5.63 / 7.06 | 256 | 0.17 | 0.997 |
| `b128` | train batch 64 → 128 (vẫn AMP) | 2664 | 2.58 | 1.712 | 37475 | 14.12 | 5.97 / 7.03 | 256 | 0.13 | 0.998 |
| **`train_fp32`** | từ `amp`: train quay lại fp32 batch 64, infer giữ fp16 | **3933** | **3.81** | **1.636** | **37728** | **14.22** | 5.85 / 6.96 | 256 | 0.24 | 0.998 |

Loss guard: mọi lượt có loss tail ≤ 1.15 × 1.868 = 2.15. Agreement ≥ 0.98 ở mọi lượt.

## Lưu ý về độ tin cậy của số đo

Lượt đo đầu tiên (commit `8a69e1e` → `c33e777`) chạy khi **một game đang dùng chung GPU** (~60 % utilization khi tôi không chạy gì). Baseline khi đó chỉ 648 / 1095 img/s và `b128` chậm hơn `amp` cả ở inference dù code inference giống hệt — dấu hiệu nhiễu môi trường chứ không phải do code. Tôi tắt game, kiểm `nvidia-smi` về ~8 %, rồi **đo lại mọi tag với đúng `pipeline.py` của commit tương ứng** (commit `ddaa28e`). Bảng trên là lượt đo lại; số cũ vẫn còn trong lịch sử git. Bài học: trước khi đo phải kiểm GPU có đang bị process khác chiếm không.

Ngay cả trên GPU rảnh vẫn có dao động khoảng ±10 %: `batch` và `train_fp32` có **cùng** vòng train fp32 batch 64 (khác duy nhất `non_blocking=True`), nhưng đo được 3486 và 3933 img/s. Vì vậy tôi không kết luận gì từ chênh lệch < 15 %.

## Từng bước: nút thắt → thay đổi → trước/sau → vì sao

### 0. Profile baseline (trước khi sửa)

`python run.py s1 profile --tag baseline`: mỗi step median **chờ dữ liệu 3.8 ms**, **move + compute 16.3 ms** ([summary](../../results/s1/profile_baseline_summary.json)). Đọc thêm:

- Baseline train: 9.70 s / 625 step = **15.5 ms/step cho 16 ảnh**.
- Bảng profiler (35 step active): `ProfilerStep` tốn **20.7 ms CPU/step** nhưng GPU chỉ chạy kernel **6.4 ms/step** (CUDA total 222.7 ms / 35). Mỗi kernel `convolution_backward` trung bình chỉ 0.15 ms. Tức là **GPU rảnh khoảng 60 % thời gian**, chờ CPU gọi op tiếp theo: với batch 16 ảnh 64×64, kernel quá nhỏ để lấp 24 SM, và chi phí Python + launch mỗi op lấn át.
- Inference baseline: p50 chỉ 2.80 ms/batch (≈ 5.7k img/s nếu chỉ tính GPU) nhưng end-to-end chỉ 2654 img/s → **hơn nửa thời gian inference là CPU đọc ảnh bằng PIL** trong `Dataset.__getitem__`.

Kết luận trước khi sửa: (1) inference bị chặn bởi **dữ liệu** (PIL resize + ToTensor từng ảnh trên CPU); (2) train bị chặn bởi **overhead mỗi step** (launch kernel, batch nhỏ, `.item()`), không phải FLOPs.

### 1. `workers4` — thay đổi KHÔNG giúp gì

- **Nút thắt thấy:** chờ dữ liệu 3.8–4.2 ms/step, PIL chạy trong main process.
- **Đổi:** `NUM_WORKERS = 4` để DataLoader làm PIL song song.
- **Trước → sau:** train 1031 → **500** img/s; infer 2654 → **175** img/s; cold start 0.11 → **10.5 s**.
- **Vì sao tệ hơn:** trên Windows, DataLoader dùng `spawn`; **mỗi lần `iter(loader)`** tạo 4 process Python mới, mỗi process import lại torch + numpy và nạp lại file `.npz` (~34 MB). Train chỉ duyệt loader 1 lần nên mất ~10 s khởi động trên epoch ~10 s. Inference còn tệ hơn: bench duyệt loader 3 lần (cold, warm-up, timed), pass timed chỉ có 125 batch nhỏ nên chi phí khởi động worker lấn át hoàn toàn. Hơn nữa ~4 ms chờ dữ liệu chỉ chiếm ~20 % step, nên dù có song song hoàn hảo cũng không thể nhanh hơn ~1.25×. Cold start 10.5 s là cái giá thật mà ② và ③ sẽ phải trả nếu giữ cách này. Có thể cứu bằng `persistent_workers=True`, nhưng cách đúng là **bỏ hẳn việc xử lý từng ảnh trên CPU** (bước 2). Đã revert về 0.

### 2. `gpu_preproc`

- **Nút thắt:** inference end-to-end chỉ đạt ~½ tốc độ GPU vì PIL; train chờ dữ liệu ~4 ms/step.
- **Đổi:** dataset nạp một lần thành tensor uint8 (N, 3, 32, 32); loader cắt nguyên batch bằng indexing (không collate từng ảnh). Trên GPU: `interpolate(bilinear, align_corners=False)` 32→64, làm tròn về [0, 255] như PIL lưu uint8, rồi chuẩn hóa. Dữ liệu qua PCIe là uint8 32×32 thay vì float32 64×64 → **nhỏ hơn 16 lần** (4× do kiểu, 4× do diện tích).
- **Trước → sau:** infer 2654 → **5618** img/s (2.12×), p95 3.83 → 3.43 ms; train 1031 → 1267 (1.23×).
- **Vì sao:** inference hết bị CPU chặn. Train chỉ tăng ít vì phần chờ dữ liệu vốn nhỏ; phần lớn step vẫn là overhead compute. Agreement giảm nhẹ 1.000 → 0.995 vì bilinear của PyTorch và PIL làm tròn khác nhau ở một vài pixel — vẫn trên ngưỡng 0.98.

### 3. `nosync`

- **Nút thắt:** `loss.item()` ở mỗi step buộc CPU chờ GPU xong (625 lần/epoch), nên CPU không thể xếp hàng kernel của step sau trong lúc GPU đang chạy step trước.
- **Đổi:** giữ loss trên GPU (`loss.detach()`), `torch.stack(...).cpu()` một lần cuối epoch.
- **Trước → sau:** train 1267 → 1328 img/s (+5 %). Infer không đổi về code (6053 so với 5618 là dao động).
- **Vì sao chỉ +5 %:** nằm trong vùng nhiễu. Sync chỉ có giá trị khi CPU còn việc để làm trước; ở batch 16, CPU **chính là** nút thắt (launch kernel), nên bỏ sync không giải phóng được nhiều. Tôi giữ thay đổi vì đúng về nguyên tắc và vì nó có lợi hơn khi batch lớn.

### 4. `batch` — thay đổi có tác dụng lớn nhất

- **Nút thắt:** mỗi step tốn ~15 ms gần như cố định bất kể ít ảnh — launch-bound.
- **Đổi:** `BATCH_SIZE` 16 → 64, `INFER_BATCH` 16 → 256 (giữ lr 0.05).
- **Trước → sau:** train 1328 → **3486** img/s; epoch 2.87 s / 157 step = **18.3 ms/step cho 64 ảnh** (so với 15.5 ms/step cho 16 ảnh): 4× số ảnh chỉ tốn thêm 18 % thời gian — xác nhận chẩn đoán launch-bound. Infer 6053 → **17409** img/s. Loss tail còn tốt hơn: 1.841 → 1.624.
- **Đánh đổi:** p95 mỗi batch 3.36 → 14.44 ms. Throughput tăng thì latency mỗi request tăng; với SLO 200 ms của ③ thì 14 ms vẫn rất xa giới hạn.

### 5. `amp` — giúp inference, làm train CHẬM hơn

- **Nút thắt:** sau bước 4, GPU đã làm việc thật; ở inference p50 14.2 ms/batch 256 là compute fp32. RTX 4060 có tensor core fp16 (matmul fp16 ≈ 16 TFLOPS so với fp32 ≈ 7.4 trong [STACK.md](STACK.md)).
- **Đổi:** train dùng `torch.autocast(float16)` + `GradScaler` + channels_last; inference `model.half()` + channels_last.
- **Trước → sau:** infer 17409 → **37665** img/s (2.16×), p50 14.21 → 5.63 ms. Train **3486 → 2463** img/s (chậm 29 %).
- **Vì sao train chậm hơn:** ảnh 64×64 với batch 64 cho kernel conv nhỏ, train vẫn còn một phần launch-bound. Autocast thêm kernel cast weight fp32 → fp16 ở **mỗi** forward, GradScaler thêm unscale + kiểm inf/NaN cho mọi tham số, channels_last thêm bước chuyển layout cho grad/BN. Số kernel tăng, phần FLOPs tiết kiệm được lại nhỏ. Inference không có các chi phí đó (weight đã là fp16 sẵn, không có backward) nên tensor core phát huy hết.

### 6. `b128` — thử cứu AMP cho train, không đủ

- **Giả thuyết:** chi phí cố định mỗi step của AMP sẽ được chia cho nhiều ảnh hơn nếu batch 128.
- **Trước → sau:** train 2463 → 2664 img/s (+8 %, vùng nhiễu), vẫn thua fp32 batch 64 (3486). Loss tail xấu đi 1.667 → 1.712 vì chỉ còn 79 step với cùng lr. Không giữ.

### 7. `train_fp32` — lượt được export

- **Đổi:** từ `amp`, train quay lại fp32 NCHW batch 64; inference giữ fp16 channels_last batch 256.
- **Kết quả:** train **3933** img/s (3.81×), loss 1.636; infer **37728** img/s (14.22×), p50 5.85 ms, p95 6.96 ms, agreement 0.998, cold start 0.24 s.
- Đây là cách tách đúng: mỗi pha dùng độ chính xác phù hợp với nút thắt của pha đó.

## Trả lời câu hỏi tự kiểm

- **Nếu chỉ sửa một thứ:** tăng batch. Bằng chứng là thời gian mỗi step gần như không đổi khi số ảnh tăng 4× (15.5 → 18.3 ms/step) — profile cho thấy compute 16 ms/step nhưng GPU chỉ bận 6.4 ms trong đó.
- **Throughput và p95:** throughput tăng do batch lớn thì latency mỗi batch tăng (3.4 → 14.4 ms ở fp32); AMP giảm lại còn 7.0 ms. Với SLO 200 ms ở ③, latency GPU không phải vấn đề; tôi chọn batch 256 fp16 (p95 7 ms) và dành phần lớn ngân sách cho chờ gom batch + mạng.
- **Cold start:** `T_cold = 0.24 s` trong [results/s1.json](../../results/s1.json) gồm dựng ResNet-18, load state_dict, chuyển lên GPU + `.half()`, và batch đầu tiên (gồm khởi tạo cuDNN). **Không** gồm khởi động Python, import torch (~vài giây) hay khởi tạo CUDA context — process bench đã trả các chi phí này khi train. Pod thật trong ③ còn phải kéo image và tải weight, nên tôi dùng thêm giả định riêng cho cold start của pod (xem DESIGN ở ③). Nếu dùng `torch.compile`, cold start sẽ tăng đáng kể (trên Windows còn cần Triton, nên tôi không thử).
