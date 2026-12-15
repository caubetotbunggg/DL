"""Local Gradio demonstration using the exact locked Bridge B checkpoint."""
import argparse
import time
from threading import Lock
import numpy as np
from PIL import Image
import torch
from pipeline import Pipeline, PROJECT

def color_mask(mask):
    # VOC bit palette; fixed across all methods.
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

def compare(pipe,image):
    if image is None: raise ValueError("Upload an image first")
    image=image.convert("RGB")
    if min(image.size)<16 or max(image.size)>1536:
        raise ValueError("Use an image with dimensions between 16 and 1536 pixels; no implicit resize.")
    lq=pipe.tensor(image)
    def sync():
        if pipe.device.type=="cuda":torch.cuda.synchronize(pipe.device)
    results=[]; times=[]
    for method in ("degraded","native","B_stride"):
        # One warmup + three measured runs; synchronized full-image restoration + A.
        with torch.no_grad():
            y=pipe.restore(lq,method); mask=pipe.predict(y,"A")
            durations=[]
            for _ in range(3):
                sync(); start=time.perf_counter()
                y=pipe.restore(lq,method);mask=pipe.predict(y,"A")
                sync();durations.append(1000*(time.perf_counter()-start))
        results.extend([as_image(y),color_mask(mask)])
        times.append(float(np.median(durations)))
    note=f"Median full-image restoration + segmentation (3 runs, ms): degraded {times[0]:.1f}; TaskTok {times[1]:.1f}; Bridge B {times[2]:.1f}. Demo timings are not the formal benchmark."
    return (*results,note)

def build_demo(pipe):
    import gradio as gr
    lock=Lock()
    def callback(image):
        with lock:return compare(pipe,image)
    with gr.Blocks(title="Direct Feature Bridge") as app:
        gr.Markdown("# Efficient Task-Driven Image Restoration\nFrozen TaskTok vs trained Bridge B (3,000 updates). Input should already be degraded. Display images clipped only for visualization; no GT accuracy is claimed.")
        image=gr.Image(type="pil",label="Upload degraded RGB")
        button=gr.Button("Compare")
        outputs=[]
        with gr.Row():
            for name in ("Degraded","Original TaskTok","Bridge B"):
                with gr.Column():
                    outputs.extend([gr.Image(label=name+" — image"),gr.Image(label=name+" — segmentation")])
        timing=gr.Textbox(label="Measured runtime",interactive=False)
        button.click(callback,inputs=image,outputs=outputs+[timing])
    return app

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--assets",required=True);p.add_argument("--repo",default=str(PROJECT.parent/"TaskTok"))
    p.add_argument("--device",default="cuda:0");p.add_argument("--port",type=int,default=7860)
    args=p.parse_args()
    pipe=Pipeline(args.assets,args.repo,args.device,external=False)
    build_demo(pipe).launch(server_name="127.0.0.1",server_port=args.port,share=False)
if __name__=="__main__":main()
