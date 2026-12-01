# S1 · Stack GPU trên máy của tôi

Nguồn: [results/env.json](../../results/env.json) (`python run.py check env`), cộng thêm `nvidia-smi` và một lệnh kiểm tra trong `.venv` (ghi ở cuối file). S1 chạy trên **GPU local**, không dùng Colab/Kaggle.

## Chuỗi từ phần cứng đến code

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ lab/s1/pipeline.py  (ResNet-18, train 1 epoch + batched inference)           │  ứng dụng
├──────────────────────────────────────────────────────────────────────────────┤
│ torchvision 0.29.1+cu126  ·  PyTorch 2.14.1+cu126  (Python 3.11.9, .venv)     │  framework
├──────────────────────────────────────────────────────────────────────────────┤
│ cuDNN 9.10.2 (91002) · cuBLAS · CUDA runtime 12.6  — đóng gói sẵn trong wheel │  thư viện + runtime
│ kernel đã biên dịch cho: sm_50 … sm_86, sm_90   (KHÔNG có sm_89)              │  (user space)
├──────────────────────────────────────────────────────────────────────────────┤
│ NVIDIA driver 580.88 (WDDM) — hỗ trợ CUDA tối đa 13.0 theo nvidia-smi         │  driver
│ Windows 11 Pro 26200 (platform.release() báo "10")                            │  OS / kernel
├──────────────────────────────────────────────────────────────────────────────┤
│ NVIDIA GeForce RTX 4060 · AD107 · Ada Lovelace · compute capability 8.9       │  phần cứng
│ 24 SM · 8 GB GDDR6 · PCIe 4.0 x8 · CPU host: Ryzen 5 7500F (6C/12T)            │
└──────────────────────────────────────────────────────────────────────────────┘
```

Điểm cần nhớ: trên laptop/PC, **CUDA runtime không cài riêng** mà đi theo wheel PyTorch (`+cu126`). Thứ duy nhất cài ở mức hệ thống là driver. Vì vậy điều kiện tương thích là: *driver phải đủ mới cho runtime trong wheel* (580.88 hỗ trợ đến 13.0 ≥ 12.6 → đạt), và *wheel phải có kernel chạy được trên kiến trúc GPU*.

## Câu 1 · Wheel build cho CUDA mới hơn mức driver hỗ trợ

Ví dụ: driver cũ chỉ hỗ trợ CUDA 11.8 nhưng cài wheel `+cu126`.

- **Triệu chứng:** `torch.cuda.is_available()` trả về `False` kèm cảnh báo *"CUDA initialization: The NVIDIA driver on your system is too old (found version 11080)…"*; nếu ép dùng `.cuda()` thì `RuntimeError` với mã `cudaErrorInsufficientDriver` (*"CUDA driver version is insufficient for CUDA runtime version"*).
- **Tầng lỗi:** ranh giới giữa **CUDA runtime** (cudart trong wheel, user space) và **driver** (nvcuda.dll / libcuda.so + kernel module). Phần cứng và code đều không sai; runtime yêu cầu một API driver mà driver chưa có.
- **Cách sửa:** nâng driver, hoặc cài wheel build cho CUDA cũ hơn (`cu118`). Trong cùng một major (12.x) thường có *minor version compatibility* nên driver 12.0+ vẫn chạy được wheel 12.6 cho phần lớn kernel, nhưng các tính năng cần PTX JIT mới vẫn có thể lỗi — nên không dựa vào điều đó khi triển khai.

## Câu 2 · Image chỉ build cho `sm_90` chạy trên GPU của tôi (sm_89)

- **Kết quả:** không chạy được. Khi khởi tạo, PyTorch cảnh báo *"NVIDIA GeForce RTX 4060 with CUDA capability sm_89 is not compatible with the current PyTorch installation"*; ở lần launch kernel đầu tiên sẽ báo **`CUDA error: no kernel image is available for execution on the device`**.
- **Lý do:** mã máy (SASS/cubin) chỉ tương thích **trong cùng major và với minor ≥ minor build**: cubin `sm_86` chạy được trên 8.9, cubin `sm_90` (Hopper, cao hơn) thì không. PTX `compute_90` cũng không cứu được vì PTX chỉ JIT **lên** kiến trúc cao hơn, không xuống thấp hơn.
- **Bằng chứng trên chính máy tôi:** `torch.cuda.get_arch_list()` của wheel đang dùng là `['sm_50', 'sm_60', 'sm_61', 'sm_70', 'sm_75', 'sm_80', 'sm_86', 'sm_90']`, tức **không có `sm_89`**. GPU vẫn chạy được vì driver chọn cubin `sm_86`. Nếu xóa hết các entry 8.x và chỉ giữ `sm_90`, máy tôi rơi đúng vào trường hợp trên.
- **Tầng lỗi:** giữa **binary của framework/ứng dụng** (kernel đã biên dịch) và **phần cứng**. Driver và runtime vẫn hợp lệ.

## Verification ladder (kiểm từ dưới lên)

Tôi tự cài PyTorch bản CUDA trong `.venv` (máy có sẵn bản `+cpu` toàn cục và driver đã cài trước). Kiểm theo thứ tự, bậc nào sai thì dừng ở bậc đó:

| Bậc | Lệnh | Kết quả |
|---|---|---|
| 1. Driver thấy GPU | `nvidia-smi` | RTX 4060, driver 580.88, CUDA 13.0, PCIe gen4 x8 |
| 2. Wheel đúng biến thể | `torch.__version__`, `torch.version.cuda` | `2.14.1+cu126`, `12.6` (bản global là `+cpu` → `is_available() = False`) |
| 3. Runtime khởi tạo được | `torch.cuda.is_available()` | `True`, capability `(8, 9)`, 24 SM |
| 4. Kernel chạy được | matmul 4096×4096 + `synchronize()` | fp32 ≈ 7.4 TFLOPS, fp16 ≈ 16.0 TFLOPS |
| 5. Thư viện | `torch.backends.cudnn.version()` | `91002` |

Bậc 4 cho thấy tensor core fp16 cho khoảng 2× fp32 với matmul lớn; con số này giải thích vì sao fp16 giúp inference ở [OPTIMISE.md](OPTIMISE.md) nhưng không tự động giúp train khi kernel nhỏ.
