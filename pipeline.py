"""Demo-only TaskTok + Bridge B, using the locked training checkpoint and original inference path."""
import hashlib
import json
import subprocess
import sys
import types
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from omegaconf import OmegaConf

PROJECT = Path(__file__).resolve().parent
COMMIT = "1d2105f9a12456630123e9e6e19987af12057937"
PATHS = {
    "swinir": "tasktok/codeformer_swinir_tiny.pt",
    "tasktok": "tasktok/checkpoints/tasktok_last.pt",
    "predictor": "tasktok/checkpoints/token_predictor_last.pt",
    "segnet": "tasktok/checkpoints/segnet_last.pt",
    "external": "torch-cache/hub/checkpoints/deeplabv3_resnet50_coco-cd0a2569.pth",
}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def require_hash(path, expected):
    path = Path(path)
    if not path.is_file() or sha256(path) != expected:
        raise ValueError(f"Missing or mismatched asset: {path}")
    return path

def bridge_module(kind):
    if kind == "A_pool":
        return nn.Sequential(nn.AvgPool2d(4, 4), nn.Conv2d(180, 768, 1))
    if kind == "B_stride":
        return nn.Conv2d(180, 768, 4, stride=4)
    raise ValueError(kind)

def pinned_repo(repo):
    repo = Path(repo).resolve()
    if not repo.exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="tasktok_checkout_", dir=repo.parent) as tmp:
            checkout = Path(tmp) / "repo"
            subprocess.run(["git", "clone", "https://github.com/jimmy9704/TaskTok.git", str(checkout)], check=True)
            subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", COMMIT], check=True)
            checkout.rename(repo)
    actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT:
        raise ValueError(f"Wrong TaskTok commit: {actual}; use a clean checkout of {COMMIT}")
    if subprocess.check_output(["git","-C",str(repo),"status","--porcelain","--untracked-files=no"],text=True).strip():
        raise ValueError("TaskTok tracked source files are modified")
    sys.path.insert(0, str(repo))
    for key in list(sys.modules):
        if key == "datasets" or key.startswith("datasets."):
            del sys.modules[key]
    local = types.ModuleType("datasets")
    local.__path__ = [str(repo/"datasets")]
    local.__package__ = "datasets"
    sys.modules["datasets"] = local
    return repo

class Pipeline:
    def __init__(self, assets, repo, device="cuda:0", external=False):
        self.assets = Path(assets).resolve()
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for the reference experiment")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.contract = json.loads((PROJECT/"checkpoints/contract.json").read_text())
        self.selection = json.loads((PROJECT/"checkpoints/selection.json").read_text())
        if self.contract["source_commit"] != COMMIT:
            raise ValueError("Unexpected source commit in checkpoint contract")
        if external:
            raise ValueError("This Space includes only evaluator A; evaluator B is not required")
        repo = pinned_repo(repo)
        from model.titok.modeling import TiTok
        from model.token_predictor import TokenPredictor
        from model.deeplabv3 import deeplabv3_mobilenet_v3_large
        from utils.common import instantiate_from_config
        from utils.tasktok import prepare_tasktok_input, reconstruct_from_tasktok_input
        from torchvision.models.segmentation import deeplabv3_resnet50
        self.prepare = prepare_tasktok_input
        self.reconstruct = reconstruct_from_tasktok_input
        weights = {key: require_hash(self.assets/rel, self.contract["weights"][key])
                   for key, rel in PATHS.items() if external or key != "external"}
        def load(module, path, strip=False):
            state = torch.load(path, map_location="cpu", weights_only=True)
            if strip:
                state = {key.removeprefix("module."): value for key, value in state.items()}
            module.load_state_dict(state, strict=True)
            return module.eval().requires_grad_(False).to(self.device)
        cfg = OmegaConf.load(repo/"configs/tasktok_bl64.yaml")
        self.swin = load(instantiate_from_config(cfg.model.swinir), weights["swinir"])
        self.tt = load(TiTok(json.loads((PROJECT/"checkpoints/titok_config.json").read_text())), weights["tasktok"])
        self.enc = self.tt.encoder
        self.pred = load(TokenPredictor(d_token=64,d_model=512,n_heads=8,n_layers=6,n_tokens=64),weights["predictor"])
        self.A = load(deeplabv3_mobilenet_v3_large(weights_backbone=None,num_classes=21,aux_loss=False),weights["segnet"],True)
        self.B = load(deeplabv3_resnet50(weights=None,weights_backbone=None,aux_loss=True),weights["external"]) if external else None
        self.mean = torch.tensor([.485,.456,.406],device=self.device).view(1,3,1,1)
        self.std = torch.tensor([.229,.224,.225],device=self.device).view(1,3,1,1)
        self.bridges = {}
        for kind in ("B_stride",):
            assert self.selection[kind]["step"] == 3000
            path = require_hash(PROJECT/f"checkpoints/{kind}.pt", self.selection[kind]["sha256"])
            self.bridges[kind] = load(bridge_module(kind),path)
        e = self.enc
        assert (e.image_size,e.patch_size,e.grid_size,e.width,e.num_latent_tokens,e.token_size)==(256,16,16,768,64,64)
        assert self.swin.upsampler=="nearest+conv" and self.swin.upscale==8

    def tensor(self, image):
        return torch.from_numpy(np.array(image.convert("RGB"),dtype=np.float32,copy=True)).permute(2,0,1).unsqueeze(0).to(self.device)/255

    def swin_features(self,x):
        swin=self.swin
        x=swin.check_image_size(x)
        x=(x-swin.mean.type_as(x))*swin.img_range
        x=swin.conv_first(x)
        return swin.conv_after_body(swin.forward_features(x))+x

    def from_patch(self,p):
        enc,tt=self.enc,self.tt
        assert tuple(p.shape[1:])==(768,16,16)
        batch=p.shape[0]; x=p.reshape(batch,768,-1).permute(0,2,1)
        cls=enc.class_embedding.unsqueeze(0).expand(batch,-1,-1).to(x.dtype)
        x=torch.cat([cls,x],dim=1)+enc.positional_embedding.to(x.dtype)
        q=tt.latent_tokens.unsqueeze(0).expand(batch,-1,-1).to(x.dtype)+enc.latent_token_positional_embedding.to(x.dtype)
        x=enc.ln_pre(torch.cat([x,q],dim=1)).permute(1,0,2)
        for block in enc.transformer:
            x=block(x)
        z=enc.ln_post(x.permute(1,0,2)[:,1+enc.grid_size**2:])
        if enc.is_legacy: z=z.reshape(batch,enc.width,enc.num_latent_tokens,1)
        else: z=z.reshape(batch,enc.num_latent_tokens,enc.width,1).permute(0,2,1,3)
        return enc.conv_out(z).reshape(batch,enc.token_size,1,enc.num_latent_tokens)

    def native_z(self,rgb):
        return self.enc(F.interpolate(rgb,size=(256,256),mode="bicubic",align_corners=False),self.tt.latent_tokens)

    def encode_patch(self, patch, method):
        """Run the shared SwinIR backbone and TiTok encoder path for one patch."""
        if method == "native":
            return self.native_z(self.swin(patch))
        if method == "B_stride":
            return self.from_patch(self.bridges[method](self.swin_features(patch)))
        raise ValueError(f"Unsupported encoder method: {method}")

    def decode(self,z):
        mixed,_,k,_,_=self.pred(z,task_id=2)
        assert int(k.item())==24
        return F.interpolate(self.tt.decoder(mixed),size=(512,512),mode="bicubic",align_corners=False)

    @torch.no_grad()
    def restore(self,lq,method):
        if method=="degraded":
            return lq
        lp,meta=self.prepare(lq,target_size=512)
        outputs=[]
        for x in lp.split(1):
            z=self.encode_patch(x, method)
            outputs.append(self.decode(z))
        y=self.reconstruct(torch.cat(outputs),meta,target_size=512)
        assert y.shape==lq.shape and torch.isfinite(y).all()
        return y

    @torch.no_grad()
    def predict(self,image,evaluator="A"):
        if evaluator=="A":
            return self.A(image)["out"].argmax(1)[0].cpu().numpy()
        if evaluator=="B" and self.B is not None:
            return self.B((image-self.mean)/self.std)["out"].argmax(1)[0].cpu().numpy()
        raise ValueError("External evaluator B not loaded")

    @torch.no_grad()
    def parity(self,lq):
        lp,_=self.prepare(lq,target_size=512)
        x=lp[:1]; capture=[]
        hook=self.swin.conv_before_upsample.register_forward_pre_hook(lambda _,args:capture.append(args[0].detach()))
        try: rgb=self.swin(x)
        finally: hook.remove()
        assert len(capture)==1
        p=self.enc.patch_embed(F.interpolate(rgb,size=(256,256),mode="bicubic",align_corners=False))
        a=self.native_z(rgb); b=self.from_patch(p)
        result={"swin":float((capture[0]-self.swin_features(x)).abs().max()),"tail":float((a-b).abs().max()),"decode":float((self.decode(a)-self.decode(b)).abs().max())}
        assert max(result.values())<=1e-5,result
        return result
