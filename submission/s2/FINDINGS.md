# S2 · Findings: một cụm worker trên laptop

Máy: AMD Ryzen 5 7500F (6 core vật lý / 12 luồng), Windows 11, Python 3.11.9, start method `spawn`.
Bằng chứng: [predictions.yaml](predictions.yaml) (commit `f6ee6f2`, trước matrix), [matrix.json](../../results/s2/matrix.json), [scale_w1_processes.json](../../results/s2/scale_w1_processes.json), [shard.json](../../results/s2/shard.json), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json), tổng hợp ở [results/s2.json](../../results/s2.json).

## 0. Lần chạy đầu trên starter (commit `83f67a8`)

| Hiện tượng | Nguyên nhân | Sửa |
|---|---|---|
| `s2 spawn`: `BrokenProcessPool` | `spawn` khởi động interpreter mới và **import lại** `demo_spawn.py`; code tạo pool ở mức module chạy lại trong mỗi process con, process con lại cố tạo pool khi đang bootstrap. | Đưa phần tạo pool vào `main()` dưới `if __name__ == "__main__":`. Vẫn giữ `spawn`. |
| `w*/processes`: `Can't pickle local object 'run_processes.<locals>.<lambda>'` | Process con nhận hàm qua pickle; pickle hàm **theo tên import được**, lambda cục bộ không có tên đó. | Gửi thẳng `fn` (hàm module-level) và `ex.map(fn, *zip(*tasks))`. |
| `w3/async`: `NotImplementedError` | Chưa viết. | `asyncio.Semaphore(n)` giới hạn n request cùng lúc; `asyncio.gather` giữ đúng thứ tự task. |
| shard: 2761 trùng, 572 mất, rank 3 nhận 0, lệch 3.25× | (1) `hash(str)` bị salt khác nhau ở mỗi process (`PYTHONHASHSEED`), nên mỗi worker có một phép chia khác; (2) khóa = mã kho, mà HCM chiếm 9/20 kiện. | (1) `zlib.crc32` ổn định giữa các process; (2) khóa = toàn bộ mã kiện (duy nhất). Kết quả: 6000 kiện đúng một lần, 0 trùng, 0 mất, lệch **1.02×**. |

Lỗi (1) của shard chỉ xuất hiện khi các process **không chung bộ nhớ**: trong một process `hash("HCM")` luôn nhất quán, nên chạy thử bằng thread sẽ không thấy lỗi.

## 1. Dự đoán so với số đo (n = 8)

Speed-up = thời gian sequential / thời gian của cách chạy đó. Sequential: W1 1.58 s, W2 1.27 s, W3 6.35 s.

| Ô | Dự đoán | Đo | Đúng/sai | Giải thích |
|---|---:|---:|---|---|
| W1 threads | 1.0 | **0.94** | đúng | GIL: chỉ một thread chạy bytecode tại một thời điểm; còn thêm chi phí chuyển thread nên chậm hơn chút. |
| W1 processes | 3.5 | **2.32** | sai (thấp hơn) | Xem mục 2: ~0.55 s chi phí cố định để spawn 8 interpreter, trong khi phần việc thật chỉ ~1.6 s. Tôi đã tính đến spawn nhưng đánh giá thấp nó trên Windows. |
| W1 async | 1.0 | **1.00** | đúng | Hàm CPU chạy trong coroutine không bao giờ `await`, nên event loop chạy lần lượt. |
| W2 threads | 4.5 | **6.89** | sai (cao hơn) | `hashlib` nhả GIL khi băm buffer > 2 KB, và SHA-256 trên Zen 4 dùng lệnh SHA-NI nên không bị giới hạn băng thông bộ nhớ như tôi nghĩ. 8 thread trên 12 luồng phần cứng tận dụng cả SMT, gần đạt n = 8. |
| W2 processes | 3.0 | **2.26** | sai (thấp hơn) | Cùng chi phí spawn ~0.5 s như W1, trên tổng việc chỉ 1.27 s → bị chi phí cố định nuốt. Threads làm cùng việc mà không trả chi phí này. |
| W2 async | 1.0 | **0.99** | đúng | Hàm đồng bộ trong event loop → tuần tự. |
| W3 threads | 7.5 | **7.84** | đúng | 96 lần chờ 60 ms, 8 thread chờ song song: lý thuyết 6.35 / (12 × 0.066) ≈ 8×. |
| W3 processes | 5.0 | **5.91** | gần đúng | Chờ song song như threads nhưng cộng ~0.27 s khởi động pool. |
| W3 async | 7.5 | **7.42** | đúng | Semaphore(8) cho đúng 8 request cùng lúc trong 1 thread; tương đương threads, ít tài nguyên hơn (không cần 8 stack OS). |

Tóm lại 6/9 ô đúng hoặc gần đúng. Các ô sai đều cùng một nguyên nhân hoặc cùng chiều: tôi **đánh giá thấp chi phí cố định của `spawn` trên Windows** (W1/W2 processes) và **đánh giá thấp khả năng song song của thư viện C khi đã nhả GIL** (W2 threads). Bài học cho ③: tiền xử lý dùng thư viện C (OpenCV, numpy, tokenizer) có thể scale bằng threads trong một process; chỉ Python thuần mới cần process riêng, và pool process phải sống lâu (khởi động một lần) chứ không tạo lại cho mỗi batch.

## 2. Đường scaling W1 và Amdahl

`python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8`:

| n | Thời gian (s) | S(n) | Hiệu suất S(n)/n |
|---:|---:|---:|---:|
| 1 | 1.77 | 1.00 | 100 % |
| 2 | 1.26 | 1.41 | 71 % |
| 4 | 0.80 | 2.20 | 55 % |
| 8 | 0.70 | 2.54 | 32 % |

Fit `S(n) = 1 / (s + (1 − s)/n)` bằng bình phương tối thiểu trên 4 điểm: **s ≈ 0.30** (sai số bình phương 0.027). Karp–Flatt từng điểm: 0.42 (n = 2), 0.27 (n = 4), 0.31 (n = 8).

Ý nghĩa: khoảng **30 % thời gian không song song được**, nên dù có vô hạn process thì W1 cũng chỉ nhanh tối đa 1/0.30 ≈ **3.3×**. Phần 30 % này **không nằm trong code W1** (16 task độc lập, không chia sẻ gì) mà là chi phí cố định của cách chạy: fit `T(n) = a + b/n` qua n = 1 và n = 8 cho a ≈ 0.55 s (khởi động pool + import trong từng process con) và b ≈ 1.22 s (việc thật). Ngoài ra máy chỉ có 6 core vật lý: ở n = 8, hai process phải dùng chung core qua SMT, nên W1 (tính số nguyên thuần) không được thêm bao nhiêu từ n = 4 lên n = 8 (2.20 → 2.54).

Hệ quả thiết kế: muốn scale phần Python thuần thì giữ worker **sống lâu** để chi phí khởi động chỉ trả một lần, đúng như một Deployment giữ pod chứ không tạo pod cho mỗi request. Khi đó `s` thực của hệ thống chỉ còn là phần tuần tự thật (gom batch, ghi kết quả).

## 3. Autoscaler: policy A (CPU, kiểu HPA) và policy B (hàng đợi, của tôi)

`T_cold = 0.24 s` lấy từ [results/s1.json](../../results/s1.json); trace seed 1739 (từ MSSV); mô phỏng 90 s, capacity 8 task/s mỗi worker, quyết định mỗi 5 s.

| | A · `policy_cpu` | B · `policy_queue` |
|---|---:|---:|
| p95 thời gian chờ | **141 s** | **1 s** |
| Tỷ lệ chờ quá SLO 2 s | 94.6 % | 0 % |
| Worker-giây | 225 | 395 |
| Task-giây trễ quá SLO | 123 127 | 0 |
| Chi phí (worker-s + 0.2 × trễ) | 24 850 | **395** |
| Số lần đổi quy mô | 0 | 9 |
| Hàng đợi lớn nhất | 1172 | 55 |
| Số worker lớn nhất | 1 | 7 |

**Vì sao A không phản ứng:** worker IO-bound bận 100 % cũng chỉ dùng ~15 % CPU. HPA thấy `cpu = 0.15 < target 0.60` nên đề xuất giảm, bị chặn ở MIN = 1. Hàng đợi lên tới 1172 task mà CPU vẫn "nhàn". A rẻ hơn về worker-giây (225 so với 395) chỉ vì **không phục vụ**: mô phỏng phải chạy tới t = 224 s mới xả xong hàng đợi.

**B làm gì** ([policy.py](../../lab/s2/policy.py)):

1. Ước lượng tốc độ đến λ = số task phục vụ giây này + (hàng đợi bây giờ − hàng đợi lần trước) / 5 s, làm mượt 50/50 để một giây nhiễu không kích hoạt cold start.
2. Số worker cần = ⌈(λ / 0.8 + waiting / drain) / capacity⌉, với drain = max(T_cold / 2, 10 s): đủ để theo kịp dòng vào ở 80 % tải, cộng phần xả backlog trong khoảng nửa cold start.
3. Scale up: so với `ready + starting`, tức worker đang khởi động được tính là đã mua, không đếm hai lần.
4. Scale down chậm: chỉ giảm khi đề xuất thấp hơn giữ trong cửa sổ max(15 s, T_cold / 2), không giảm khi vẫn còn > 1 khoảng quyết định việc trong hàng đợi.

**Độ nhạy theo cold start** (cùng seed 1739, chạy bằng `sim.replay`):

| T_cold | Chi phí A | Chi phí B | p95 chờ B | Worker-giây B |
|---:|---:|---:|---:|---:|
| 0.24 s (của tôi) | 24 850 | 395 | 1 s | 395 |
| 10 s | 24 850 | 628 | 4 s | 465 |
| 20 s | 24 850 | 2 408 | 11 s | 655 |
| 40 s | 24 850 | 7 617 | 30 s | 710 |

Cold start càng dài thì B càng tốn, vì burst (8–15 s) **ngắn hơn một cold start**: worker gọi lúc burst bắt đầu chỉ sẵn sàng khi burst đã qua. Cách duy nhất giảm phần trễ khi T_cold = 40 s là giữ sẵn worker (`replicas_min` cao hơn, tốn worker-giây) hoặc **giảm T_cold** — đó là lý do S1 coi cold start là một con số cần đo. Với T_cold = 0.24 s của model tôi trong lab, autoscale gần như "miễn phí"; nhưng đó chưa phải cold start của một pod thật (xem ③).

**Kiểm trên seed khác:** `python run.py grade` replay trên 3 seed công khai × T_cold 10/40 s: chi phí B so với policy tham chiếu = ×0.95, ×0.96, ×0.85, ×1.03, ×0.97, ×0.93. Tôi cũng tự chạy 60 seed khác (100–159) × T_cold 10/20/30/40 s: B rẻ hơn A ở **240/240** trường hợp, trung vị chi phí B/A = 0.14. Tham số (ρ = 0.8, drain = T_cold/2) được chọn bằng cách so ba biến thể trên toàn bộ tập seed này chứ không chỉnh theo seed công khai.
