# Direct Feature Bridge — local demo

Demo Gradio so sánh phân đoạn của ảnh suy giảm, TaskTok gốc và Bridge B. Ứng dụng chạy trên máy, mặc định chỉ lắng nghe tại `127.0.0.1`, không cần Hugging Face Space hay quota ZeroGPU.

## Chạy trên máy này

Mở Terminal trong thư mục dự án và chạy:

```bash
./run_local.sh
```

Sau đó mở <http://127.0.0.1:7860>. Chọn ảnh mẫu hoặc tải ảnh lên, rồi bấm **Compare**. Lần đầu có thể mất thời gian nạp model; model sẽ được giữ trong bộ nhớ cho các lượt tiếp theo. Bản được chuẩn bị trên máy này đã có trọng số, mã TaskTok và 10 ảnh mẫu.

Ứng dụng tự chọn Apple MPS nếu khả dụng, sau đó CUDA hoặc CPU. Có thể chỉ định thiết bị nếu cần:

```bash
BRIDGE_DEVICE=mps ./run_local.sh
# hoặc BRIDGE_DEVICE=cpu ./run_local.sh
```

Đối với MPS và CPU, demo chấp nhận ảnh từ 16 đến 512 pixel mỗi cạnh; ảnh lớn hơn cần được thu nhỏ trước. `PYTORCH_ENABLE_MPS_FALLBACK=1` cho phép các phép toán không được MPS hỗ trợ chạy bằng CPU. Thời gian trong demo chỉ để tham khảo, không phải benchmark T4.

Demo hiển thị thời gian riêng cho **encoder** (SwinIR và TiTok encoder, bao gồm Bridge trên nhánh Bridge). Hai đường chạy cùng các patch của ảnh; thời gian tạo patch, decoder và phân đoạn không được tính. Mỗi đường được làm nóng một lượt, sau đó lấy trung vị 5 lượt có đồng bộ GPU. Phần phục hồi toàn ảnh và phân đoạn được đo riêng; hộp chọn cho phép đo phần này 3 lượt sau làm nóng. Đây là phép đo tương tác, có thể thay đổi theo ảnh và tải máy.

## Cài trên máy khác

Cần Python 3.10–3.13, Git, và bộ trọng số tương ứng với `checkpoints/contract.json`. `run_local.sh` tạo `.venv` và cài thư viện nếu chưa có. Ở lần khởi tạo model đầu tiên, chương trình tự clone TaskTok và checkout commit `1d2105f9a12456630123e9e6e19987af12057937` nếu chưa có thư mục `TaskTok/`; cần Internet cho bước đó. Có thể đặt `TASKTOK_REPO` trỏ đến một checkout sạch đúng commit.

Các trọng số pretrained **không nằm trong Git**. Đặt đủ bốn tệp theo cấu trúc sau, hoặc dùng `ASSET_DIR` trỏ đến thư mục `assets` tương ứng:

```text
assets/tasktok/codeformer_swinir_tiny.pt
assets/tasktok/checkpoints/tasktok_last.pt
assets/tasktok/checkpoints/token_predictor_last.pt
assets/tasktok/checkpoints/segnet_last.pt
```

Trên máy đang chuẩn bị demo, bạn có thể sao chép thư mục `assets` từ `Bridge_HF_Space`. `checkpoints/B_stride.pt` là trọng số Bridge của dự án và được theo dõi trong Git. Trước khi chạy model, ứng dụng kiểm tra SHA-256 của các trọng số theo contract. Có thể kiểm tra riêng bằng `.venv/bin/python verify_assets.py`; thêm `--smoke` để chạy một ảnh thử thực sự.

Mười ảnh ví dụ được chọn để thấy rõ khác biệt ở mask. Chúng chỉ nằm trong bản local này, **không được đưa vào Git**; chi tiết nguồn và điều kiện sử dụng nằm ở `examples/SOURCES.md`. Nếu tự cung cấp ảnh, đặt file theo mẫu `examples/*_input.png` để hiện trong giao diện. Các ảnh lựa chọn có chủ đích không đại diện cho hiệu quả trung bình của model.

## Giới hạn

Ảnh phải suy giảm từ trước; demo không tự tạo Mix-B. Các bản đồ phân đoạn là dự đoán của DeepLabV3-MobileNetV3 với lớp VOC, không phải nhãn chuẩn. Chương trình không đánh giá độ chính xác khi không có ground truth. Đây là demo Bridge B. Các notebook, mã đánh giá, checkpoint và kết quả từ gói nghiên cứu gốc nằm trong `research/`; chúng có yêu cầu dữ liệu và môi trường riêng theo `research/README.md`, và chưa được kiểm thử lại trong lần chuyển demo sang Mac này. Ảnh ví dụ nghiên cứu cũng chỉ được giữ local.

TaskTok gốc: <https://github.com/jimmy9704/TaskTok>. Kiểm tra giấy phép của mã, trọng số và ảnh gốc trước khi tái phân phối hoặc sử dụng ngoài mục đích được cho phép.
