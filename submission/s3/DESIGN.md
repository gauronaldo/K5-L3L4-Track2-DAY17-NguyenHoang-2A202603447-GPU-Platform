# Phân loại ảnh kiện hàng LogiX-VN · từ 1 hub lên 100 hub

> Số máy đọc: [design.yaml](design.yaml) · manifest: [manifests/](manifests/) · bằng chứng tự đo cho phần này: [evidence/](evidence/) (`serve_curve.json`, `cold_start.json`, kèm script để chạy lại).
> Dùng lại **đúng model ở ①** (ResNet-18, ảnh 64×64, fp16 khi phục vụ), nên các con số GPU là số đo của chính ứng dụng này.

**Tóm tắt 30 giây.** 3000 ảnh/s lúc đỉnh, SLO p95 200 ms. Nút thắt **không phải GPU**: một GPU đã đủ cho cả 100 hub, nên tầng GPU được định cỡ theo **độ sẵn sàng** (2 replica ở 2 zone, mỗi cái gánh được toàn bộ tải), còn tầng phải scale nhiều nhất là **tiền xử lý trên CPU**. GPU dư công suất được chia (time-slicing) cho retrain ban đêm qua Kueue. Phương án CPU-only rẻ hơn ở tải hiện tại; điểm hòa vốn ≈ 3.6k rps trung bình.

## 1. Ứng dụng và tải

**Ai dùng:** hệ thống chia kiện tự động ở hub. Mỗi làn băng chuyền có 2 camera; khi kiện đi qua, ảnh được gửi lên, model trả về loại kiện, PLC điều khiển cánh gạt đẩy kiện vào đúng làn.

**Đường đi của một request:**

```text
camera ─JPEG ~40 KB─▶ ingest ─▶ Redis stream ─▶ preprocess (decode, crop 64×64 uint8)
                                                    │
        PLC cánh gạt ◀── kết quả ◀── classifier GPU ◀┘  (gom batch ≤ 32 ảnh / ≤ 10 ms, fp16)
```

| Đại lượng | Giá trị | Vì sao tôi tin |
|---|---|---|
| Tải hiện tại (1 hub thí điểm) | 30 ảnh/s lúc đỉnh | 5 làn × 2 camera × 3 kiện/s; băng 2 m/s, kiện cách nhau ~0.67 m |
| **λ peak** (100 hub) | **3000 ảnh/s** | 100× hub, giả định các hub cùng múi giờ nên đỉnh tối trùng nhau (trường hợp xấu nhất) |
| Peak / trung bình | 3 | trung bình ~1000 ảnh/s trong 16 giờ vận hành; đỉnh 18–22h và ngày sale |
| Số ảnh/ngày | ~57.6 triệu | 1000 × 16 h × 3600 s |
| **SLO p95** | **200 ms** | camera cách cánh gạt 0.5 m, băng 2 m/s → 250 ms; chừa 50 ms cho PLC |

**Nếu giả định sai:** (a) tải gấp đôi (6000 rps) → classifier vẫn trong trần 4 replica (4 × 8000 × 0.35 = 11 200 rps), preprocess cần 11 replica (trần 12); (b) hub lệch múi giờ/đỉnh không trùng → peak thật thấp hơn, chỉ tốn thêm tiền ở `replicas_min`; (c) SLO chặt hơn (băng 3 m/s → ~150 ms) → vẫn đạt vì p50 toàn tuyến ~65 ms, nhưng phải giảm `max-queue-delay` 10 → 5 ms.

## 2. Nút thắt nằm ở đâu, và tôi biết bằng cách nào

| Bước | Loại | Bằng chứng |
|---|---|---|
| Nhận ảnh, đẩy vào stream | **IO-bound** | Như W3 ở ②: async 7.42×, threads 7.84× với 8 request; chờ mạng không cần CPU. → server async, scale theo concurrency. |
| Decode JPEG + crop | **CPU-bound, thư viện C** | Như W2 ở ②: thư viện C nhả GIL nên **threads** đạt 6.89× với 8 thread, trong khi processes chỉ 2.26× vì chi phí spawn. → mỗi pod 4 vCPU dùng thread pool, không fork process cho mỗi ảnh. Nếu phần này là Python thuần, đường scaling W1 cho Amdahl s ≈ 0.30 (tối đa ~3.3×), tức là phải scale ra **nhiều pod** chứ không thêm process trong một pod. |
| Phân loại | **GPU, nhưng launch-bound ở batch nhỏ** | ① : `X_gpu = 37 728 img/s` ở batch 256, p95 6.96 ms/batch. Tự đo thêm ([serve_curve.json](evidence/serve_curve.json)): latency **gần như phẳng ~3 ms từ batch 1 đến 64** (batch 1: 301 img/s; batch 32: 10 805 img/s; batch 128: 36 939 img/s). |
| Tiền xử lý trên GPU | — | ① tag `gpu_preproc`: đưa resize/normalize lên GPU và gửi uint8 giúp inference 2.12×; pipeline phục vụ giữ cách đó. |

Kết luận: GPU **cần batch** để có throughput; với λ = 3000 rps chia cho 2 replica, mỗi replica nhận 1500 rps → trong cửa sổ 10 ms gom được ~15 ảnh/batch → GPU chỉ bận ~3 ms mỗi 10 ms. Cái giới hạn thật là CPU decode ảnh và độ sẵn sàng, không phải FLOPs.

## 3. Sizing

Công thức: `replicas = ⌈λ·share / (X·ρ)⌉`, Little `L = λ·W`, headroom `λ·T_cold`.

| Tầng | X (rps/replica) | ρ | Replicas peak | Min | W (s) | L = λW | T_cold | λ·T_cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ingest | 1000 | 0.6 | ⌈3000/600⌉ = **5** | 2 | 0.015 | 45 | 5 s | 15 000 |
| preprocess | 800 | 0.7 | ⌈3000/560⌉ = **6** | 2 | 0.008 | 24 | 8 s | 24 000 |
| classifier (GPU) | 8000 | 0.35 | ⌈3000/2800⌉ = **2** | 2 | 0.020 | 60 | 20 s | 60 000 |

**Nguồn của X:**
- classifier 8000: đo batch 32 fp16 = 10 805 img/s (p50 2.96 ms) trên RTX 4060, trừ ~25 % cho gRPC, copy, deserialize. Tôi **không** dùng 37 728 của ① vì phục vụ thật không có batch 256 sẵn. L4 cùng kiến trúc Ada (sm_89) với RTX 4060 và mạnh hơn; tôi giả định bằng nhau cho an toàn.
- preprocess 800: decode JPEG 640×480 bằng libjpeg-turbo ~4–5 ms/ảnh/core × 4 vCPU, nhân hiệu suất threads 0.86 đo ở W2 (6.89/8). **Giả định, chưa đo trên ảnh thật.**
- ingest 1000: server async, chủ yếu chờ IO; giả định.

**Vì sao ρ = 0.35 cho GPU:** 2 replica nằm ở 2 zone. Khi một zone hỏng, replica còn lại nhận toàn bộ 3000 rps và phải ở ρ ≤ 0.7, nên lúc bình thường mỗi replica chỉ chạy 0.7 / 2 = 0.35.

**Headroom λ·T_cold:**
- T_cold pod GPU 20 s gồm: **3.57 s cold start toàn process tự đo** ([cold_start.json](evidence/cold_start.json): import torch 2.53 s, CUDA context 0.09 s, build 0.09 s, lên GPU + fp16 0.02 s, batch đầu 0.18 s), + tạo container, kéo weight 45 MB, warm-up batch 1/8/32, chu kỳ readinessProbe. Image đã pre-pull sẵn trên node. ① chỉ đo phần 0.24 s (build + load + batch đầu) vì process bench đã import torch rồi.
- Trong 20 s đó có **60 000 ảnh** đến. Hàng đợi chỉ được giữ tối đa λ × 0.2 s = 600 ảnh mà không vỡ SLO, nên **không thể chờ scale phản ứng** cho tầng GPU → công suất dự phòng phải có sẵn (N+1 ở trên). Điều này khớp với ②: với T_cold = 20 s, policy hàng đợi của tôi vẫn có p95 chờ 11 s (so với 1 s khi T_cold = 0.24 s).
- Tầng preprocess: đỉnh tối tăng dần trong ~30 phút (~1.1 rps/s), trong 8 s cold start λ chỉ tăng ~9 rps → scale theo hàng đợi kịp. Riêng cú dồn đột ngột (hub có sự cố mạng gửi bù) dùng 30 % dư của ρ = 0.7: 6 × 800 × 0.3 = 1440 rps.

**Latency toàn tuyến (p50 ước lượng):** ingest 15 + 2 hop stream ~10 + preprocess 8 + classifier 20 + trả kết quả ~10 ≈ **63 ms**; L toàn hệ thống ≈ 3000 × 0.063 ≈ 190 ảnh đang xử lý.

**VRAM:** ResNet-18 11.7 M tham số × 2 byte (fp16) ≈ 23 MB weight; activation batch 32 ảnh 64×64 vài chục MB; CUDA context ~0.3–0.5 GB → **< 1 GB trên 24 GB của L4**. Không phải LLM nên không có KV cache.

## 4. Kiến trúc

```mermaid
flowchart LR
  subgraph HUB["100 hub · edge"]
    CAM[camera ×10/hub] --> EB[edge box: nén JPEG, gắn camera_id]
  end
  EB -- gRPC --> IN
  subgraph K8S["GKE · asia-southeast1 · 2 zone"]
    IN["ingest · Deployment<br/>async · scale: concurrency"] --> RS[(Redis stream)]
    RS --> PP["preprocess · Deployment<br/>threads · scale: stream lag (KEDA)"]
    PP -- uint8 64×64 --> CL["classifier · Deployment<br/>L4 time-slice · batch ≤32/10 ms<br/>scale: batch queue (KEDA) · min 2"]
    CL --> OUT[kết quả → PLC + log]
    RT["retrain · Job (Kueue)<br/>ban đêm, mượn slice GPU rảnh"] -.-> CL
  end
  OUT -- "< 200 ms" --> PLC[cánh gạt]
```

| Tầng | Loại | Scale theo | Vì sao không dùng CPU làm tín hiệu |
|---|---|---|---|
| ingest | Deployment | concurrency (request đang mở) | Server async chờ mạng: CPU thấp cả khi quá tải — đúng như policy CPU ở ② (CPU 15 %, hàng đợi 1172, p95 chờ 141 s). |
| preprocess | Deployment | độ trễ Redis stream (KEDA) | CPU **có** phản ánh tải ở tầng này, nhưng stream lag nhìn thấy dồn việc **trước** khi CPU bão hòa và đo trực tiếp thứ SLO quan tâm. |
| classifier | Deployment (server tự viết theo giao thức KServe v2) | số request chờ trong batcher + p95 queue wait | GPU utilization cao không có nghĩa là chậm (batch lớn là tốt); chờ trong hàng đợi mới là thứ khách hàng cảm nhận. |
| retrain | Job qua Kueue | quota | Không phục vụ online; chạy khi có slice rảnh. |

Không dùng serverless cho classifier: cold start pod ~20 s (và node GPU mới 3–5 phút) lớn hơn SLO 100 lần, nên không scale về 0.

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

- **Loại: NVIDIA L4 (24 GB, Ada, sm_89).** Cùng kiến trúc với RTX 4060 tôi đo ở ①, nên fp16/tensor core và binary wheel `cu126` (chạy nhờ kernel sm_86, xem [STACK.md](../s1/STACK.md)) giữ nguyên hành vi. T4 rẻ hơn nhưng là Turing (sm_75), số đo ① không chuyển sang được; A100/H100 quá thừa cho model 23 MB.
- **Số lượng:** 2 L4 thường trực (1/zone), trần 4 khi ngày sale.
- **Chia sẻ: time-slicing, 2 slice/GPU** ([gpu-time-slicing.yaml](manifests/gpu-time-slicing.yaml)). Classifier chỉ dùng ~19 % compute (3000 / (2 × 8000)) và < 1 GB VRAM. L4 **không hỗ trợ MIG**; MPS cho chia compute tốt hơn nhưng một lỗi CUDA có thể kéo sập mọi client chung server MPS — không chấp nhận được cho dây chuyền đang chạy. Time-slicing không cô lập bộ nhớ, nên chỉ ghép với workload nội bộ.
- **Nhiều team, quota bằng Kueue** ([kueue-quota.yaml](manifests/kueue-quota.yaml)): `sorting-online` quota 4 slice, ưu tiên cao, được quyền lấy lại; `vision-research` quota 2 và mượn thêm tối đa 2 khi sorting không dùng. Ban đêm tải ~1/3 peak → retrain chạy trên slice rảnh. ① đo train 3933 img/s (fp32, batch 64) → 1 triệu ảnh/epoch ≈ 4.2 phút, 5 epoch < 30 phút, gọn trong ca đêm.

## 6. Manifest

| File | Nội dung |
|---|---|
| [classifier.yaml](manifests/classifier.yaml) | Deployment 2 replica trải 2 zone, `nvidia.com/gpu: 1`, startupProbe 60 s, **readinessProbe** chỉ đạt khi model đã nạp lên GPU và warm-up xong; Service; PodDisruptionBudget `minAvailable: 1`; rollout `maxUnavailable: 0`. |
| [autoscaling.yaml](manifests/autoscaling.yaml) | KEDA ScaledObject cho classifier (batch queue ≥ 56 = L mỗi replica, hoặc p95 queue wait > 30 ms; scale-down chậm 5 phút) và preprocess (Redis stream lag). |
| [gpu-time-slicing.yaml](manifests/gpu-time-slicing.yaml) | Cấu hình device plugin: 1 L4 = 2 slice. |
| [kueue-quota.yaml](manifests/kueue-quota.yaml) | ResourceFlavor, 2 ClusterQueue cùng cohort, LocalQueue và Job retrain ban đêm. |

## 7. Khi nó hỏng

| # | Tình huống (riêng của ứng dụng này) | Phát hiện | Phản ứng |
|---|---|---|---|
| 1 | Camera bẩn, lóa hoặc lệch góc sau bảo trì: model **vẫn trả lời** nhưng sai, chia nhầm hàng loạt | Phân bố độ tự tin top-1 **theo camera_id**: tỷ lệ < 0.6 tăng > 3× so với 7 ngày trước; tỷ lệ kiện bị trả về ở cuối làn | Chuyển riêng camera đó sang "làn thủ công", báo kỹ thuật hub. Không rollback model vì lỗi nằm ở đầu vào. |
| 2 | Ngày sale: đỉnh vượt 3000 rps, node GPU mới cần 3–5 phút | p95 queue wait trong batcher > 30 ms; stream lag tăng 3 lần lấy mẫu liên tiếp | KEDA lên tối đa 4 replica trên node dự phòng; preprocess scale theo lag; nếu còn quá tải thì tăng max batch 32 → 128 (đo: 3.47 ms, 36 939 img/s) — đổi latency lấy throughput. |
| 3 | Model mới lệch tiền xử lý so với lúc train (đúng loại lỗi tôi gặp ở ①: resize GPU khác PIL làm agreement 1.000 → 0.995) hoặc đổi thứ tự lớp | Shadow 1 % traffic: agreement model mới vs cũ < 98 % (cùng ngưỡng bench ①), hoặc tỷ lệ một lớp lệch > 20 % | Canary dừng ở 0 %, giữ model cũ; chạy lại bộ ảnh tham chiếu cố định để tìm chỗ lệch. |
| 4 | Một zone mất hoặc node GPU bị thu hồi đúng giờ cao điểm | Pod Ready của classifier < 2; lỗi gRPC 5xx từ preprocess > 1 % | Replica còn lại gánh 3000 rps ở ρ = 0.375 (đã tính N+1); PDB chặn drain đồng thời; ảnh quá hạn SLO cho kiện đi làn thủ công thay vì dừng băng. |

Phát hiện sớm: #1 và #3 đều theo dõi **phân bố đầu ra** chứ không chỉ lỗi HTTP, vì cả hai đều "khỏe" về mặt hạ tầng.

## 8. Chi phí và một phương án rẻ hơn

Giá giả định (on-demand, Singapore, cần kiểm lại khi mua): 1 L4 + 4 vCPU ≈ **0.85 USD/h**; vCPU thường ≈ 0.04 USD/h.

**Phương án A (thiết kế trên), một ngày bình thường:**

| Hạng mục | Tính | USD/ngày |
|---|---|---:|
| GPU tối thiểu | 2 × 24 h = **48 GPU-h** × 0.85 | 40.8 |
| ingest | (3 pod × 16 h + 2 × 8 h) × 2 vCPU = 128 vCPU-h × 0.04 | 5.1 |
| preprocess | (3 pod × 16 h + 2 × 8 h) × 4 vCPU = 256 vCPU-h × 0.04 | 10.2 |
| Redis, giám sát | giả định | ~1.0 |
| **Tổng** | | **~57** |

57 USD / 57.6 triệu ảnh = **~0.001 USD / 1000 request** (riêng GPU ~0.0007). Ngày sale: GPU lên **80 GPU-h** (4 × 16 h + 2 × 8 h) = 68 USD.

**Phương án B, rẻ hơn: bỏ GPU, chạy classifier trên CPU.** Tôi đo cùng model fp32 trên 6 core laptop ([serve_curve.json](evidence/serve_curve.json)): batch 64 → **1141 img/s, p95 60 ms**. Quy về vCPU cloud (yếu hơn core laptop, có SMT) tôi lấy 120 img/s/vCPU, ở ρ = 0.7 là 84 rps/vCPU.

- Peak 3000 rps → 36 vCPU; trung bình 1000 rps → 12 vCPU; ngoài giờ giữ 8 vCPU cho HA → ~256 vCPU-h/ngày ≈ **10 USD/ngày** thay cho 40.8 USD GPU → tổng ~27 USD/ngày, **rẻ hơn ~53 %**.
- **Cái giá phải trả:** latency mỗi batch 60 ms thay vì 3–4 ms (vẫn trong SLO nhưng ăn 30 % ngân sách 200 ms, còn ít chỗ cho mạng chậm); phải scale 12 → 36 vCPU mỗi tối (nhiều pod, nhiều cold start hơn); nếu sau này thêm model nặng hơn (ví dụ phát hiện kiện móp méo kiểu YOLOX) thì throughput CPU giảm hàng chục lần trong khi GPU còn dư ~80 %; và mất chỗ chạy retrain ban đêm.

**Điểm hòa vốn A vs B:** A trả cố định 2 × 0.85 = 1.70 USD/h cho tới 5600 rps (N+1). B tốn 0.04 / 84 ≈ 0.00048 USD cho mỗi rps-giờ. Hòa vốn khi λ trung bình ≈ 1.70 / 0.00048 ≈ **3600 rps** — gấp 3.6 lần tải trung bình hiện tại. Trên mức đó, mỗi L4 thêm vào phục vụ 4800 rps ở ρ = 0.6, tức 0.00018 USD/rps-h, rẻ hơn CPU 2.7 lần.

**Quyết định:** với đúng một model nhỏ này và tải hiện tại, B rẻ hơn. Tôi vẫn chọn A vì GPU pool được dùng chung: một nửa slice dành cho retrain/model khác qua Kueue, nên phần GPU thật sự tính cho classifier chỉ ~20 USD/ngày, chênh với B còn ~10 USD/ngày, đổi lại latency thấp hơn 15 lần và còn dư công suất cho model thứ hai. Nếu sau 3 tháng không có workload nào khác dùng slice còn lại, tôi chuyển sang B — đó là điều kiện xem lại quyết định.
