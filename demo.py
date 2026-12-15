"""Compare the locked model against native TaskTok and degraded input."""
import time
import numpy as np
from PIL import Image, ImageOps
import torch

def color_mask(mask):
    palette=np.zeros((256,3),dtype=np.uint8)
    for i in range(256):
        v=i
        for j in range(8):
            palette[i,0]|=(v&1)<<(7-j)
            palette[i,1]|=((v>>1)&1)<<(7-j)
            palette[i,2]|=((v>>2)&1)<<(7-j)
            v>>=3
    return Image.fromarray(palette[mask.astype(np.uint8)])

def as_image(t):
    a=t[0].permute(1,2,0).detach().cpu().numpy()
    return Image.fromarray(np.rint(np.clip(a,0,1)*255).astype(np.uint8))

def compare(pipe, image, benchmark=False):
    if image is None: raise ValueError("Upload an image first.")
    image=ImageOps.exif_transpose(image).convert("RGB")
    gpu=pipe.device.type=="cuda"
    limit=1536 if gpu else 512
    if min(image.size)<16 or max(image.size)>limit:
        raise ValueError(f"Use an image between 16 and {limit} pixels per side on this hardware. No implicit resize.")
    lq=pipe.tensor(image)
    def sync():
        if gpu: torch.cuda.synchronize(pipe.device)
        elif pipe.device.type == "mps": torch.mps.synchronize()
    results=[]; times=[]
    runs=3 if benchmark else 1
    for method in ("degraded","native","B_stride"):
        with torch.no_grad():
            if benchmark:
                y=pipe.restore(lq,method); mask=pipe.predict(y,"A")
                del y,mask
            durations=[]
            for _ in range(runs):
                sync(); start=time.perf_counter()
                y=pipe.restore(lq,method); mask=pipe.predict(y,"A")
                sync(); durations.append(1000*(time.perf_counter()-start))
        results.extend([as_image(y),color_mask(mask)])
        times.append(float(np.median(durations)))
        del y,mask
    # Match the experiment's encoder scope: SwinIR + TiTok encoding, including
    # the Bridge convolution on its path, but excluding decoder and segmentation.
    # Extract patches once, outside the timed region, for the same image on each path.
    with torch.no_grad():
        patches, _ = pipe.prepare(lq, target_size=512)
        patch_list = tuple(patches.split(1))
        encoder_times = []
        for method in ("native", "B_stride"):
            def encode_all():
                for patch in patch_list:
                    z = pipe.encode_patch(patch, method)
                    del z
            encode_all()
            sync()
            samples = []
            for _ in range(5):
                sync()
                start = time.perf_counter()
                encode_all()
                sync()
                samples.append(1000 * (time.perf_counter() - start))
            encoder_times.append(float(np.median(samples)))
    native_ms, bridge_ms = encoder_times
    saving = (1 - bridge_ms / native_ms) * 100 if native_ms else 0.0
    note=(f"Thiết bị: {pipe.device} | Encoder: trung vị 5 lượt sau làm nóng, "
          f"{len(patch_list)} patch/ảnh\n"
          f"Encoder (SwinIR + TiTok): TaskTok {native_ms:.1f} ms | "
          f"Bridge B {bridge_ms:.1f} ms | chênh lệch {saving:+.1f}% "
          "(dương = Bridge nhanh hơn).\n"
          f"Phục hồi toàn ảnh + phân đoạn: Degraded {times[0]:.1f} ms | "
          f"TaskTok {times[1]:.1f} ms | Bridge B {times[2]:.1f} ms "
          f"({'trung vị 3 lượt sau làm nóng' if benchmark else '1 lượt'}).\n"
          "Encoder không gồm decoder hay phân đoạn; thời gian mang tính tham khảo, "
          "không phải benchmark T4 và không có nhãn chuẩn.")
    return (*results,note)
