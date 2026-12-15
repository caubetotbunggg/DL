"""Validate assets and optionally run one real inference; never train."""
import argparse
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import torch
from PIL import Image
from pipeline import Pipeline, PROJECT
from assets_loader import resolve_assets
from demo import compare
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    assets=resolve_assets()
    print("All four upstream checkpoint SHA256 hashes verified:",assets)
    if args.smoke:
        device="mps" if torch.backends.mps.is_available() else ("cuda:0" if torch.cuda.is_available() else "cpu")
        pipe=Pipeline(assets,PROJECT/"TaskTok",device,external=False)
        image=Image.new("RGB",(256,256),(110,130,150))
        result=compare(pipe,image)
        print(result[-1])
        print("Smoke inference completed.")
