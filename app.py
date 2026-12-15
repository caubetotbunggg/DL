"""Local Gradio demo for Direct Feature Bridge."""
import logging
import os
from pathlib import Path
from threading import Lock

# Some PyTorch operations used by TaskTok may need a CPU fallback on Apple Silicon.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import gradio as gr
import torch

from assets_loader import resolve_assets
from demo import compare
from pipeline import Pipeline, PROJECT

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("bridge-local")


def select_device():
    requested = os.getenv("BRIDGE_DEVICE", "auto").strip().lower()
    if requested == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda:0"
        return "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable; choose BRIDGE_DEVICE=cpu.")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; choose BRIDGE_DEVICE=cpu or mps.")
    if requested not in ("mps", "cpu") and not requested.startswith("cuda"):
        raise ValueError("BRIDGE_DEVICE must be auto, mps, cpu, or a CUDA device.")
    return requested


DEVICE = select_device()
PIPE = None
LOCK = Lock()


def load_pipeline():
    global PIPE
    if PIPE is None:
        if DEVICE == "cpu":
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        assets = resolve_assets()
        repo = Path(os.environ.get("TASKTOK_REPO", str(PROJECT / "TaskTok")))
        PIPE = Pipeline(assets, repo, DEVICE, external=False)
        log.info("Bridge B initialized on %s", DEVICE)
    return PIPE


def callback(image, benchmark):
    if image is None:
        raise gr.Error("Chọn ảnh mẫu hoặc tải ảnh lên trước nhé.")
    limit = 1536 if DEVICE.startswith("cuda") else 512
    if min(image.size) < 16 or max(image.size) > limit:
        raise gr.Error(f"Kích thước ảnh phải từ 16 đến {limit} pixel mỗi cạnh.")
    with LOCK:
        try:
            return compare(load_pipeline(), image, benchmark)
        except (ValueError, FileNotFoundError) as exc:
            log.exception("Không thể kiểm tra ảnh hoặc trọng số")
            raise gr.Error(str(exc)) from None
        except Exception:
            log.exception("Không thể chạy model")
            raise gr.Error("Không thể chạy model. Xem thông báo trong terminal.") from None


with gr.Blocks(title="Direct Feature Bridge") as app:
    gr.Markdown("# Direct Feature Bridge\n"
                "So sánh ảnh đầu vào, TaskTok và Bridge B với cùng bộ phân đoạn VOC. "
                "Các mask là dự đoán và có thể sai.")
    gr.Markdown(f"**Thiết bị:** `{DEVICE}`. Model được nạp khi bấm Compare lần đầu.")
    with gr.Row():
        image = gr.Image(type="pil", label="Ảnh suy giảm")
        with gr.Column():
            benchmark = gr.Checkbox(value=False, label="Đo phục hồi + phân đoạn 3 lần (chậm hơn)")
            button = gr.Button("Compare", variant="primary")
    examples = sorted((PROJECT / "examples").glob("*_input.png"))
    if examples:
        gr.Markdown("### Ảnh mẫu\nChọn ảnh rồi bấm **Compare**. "
                    "Nguồn và điều kiện sử dụng: `examples/SOURCES.md`.")
        gr.Examples(examples=[[str(p)] for p in examples], inputs=image,
                    examples_per_page=10, label="Chọn ảnh mẫu")
    outputs = []
    with gr.Row():
        for name in ("Degraded", "Original TaskTok", "Bridge B"):
            with gr.Column():
                outputs.extend([gr.Image(label=name + " — ảnh", interactive=False),
                                gr.Image(label=name + " — segmentation", interactive=False)])
    timing = gr.Textbox(label="Thời gian tham khảo", interactive=False, lines=6)
    button.click(callback, inputs=[image, benchmark], outputs=outputs + [timing],
                 concurrency_limit=1, api_name=False)


if __name__ == "__main__":
    app.queue(default_concurrency_limit=1, max_size=8).launch(
        server_name="127.0.0.1", server_port=int(os.environ.get("PORT", "7860")),
        share=False, show_error=False)
