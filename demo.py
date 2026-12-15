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
    note=(f"Device: {pipe.device} | {'median of 3 measured runs after warm-up' if benchmark else 'one measured run (may include cold-start overhead)'}\n"
          f"Full-image restoration + segmentation: degraded {times[0]:.1f} ms | TaskTok {times[1]:.1f} ms | Bridge B {times[2]:.1f} ms.\n"
          "Interactive timings are not the formal T4 benchmark. No ground-truth segmentation is supplied.")
    return (*results,note)
