"""Fixed-checkpoint evaluation; confirmation inputs require independent provenance."""
import argparse
import json
import time
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity
from tqdm.auto import tqdm
from pipeline import Pipeline, PROJECT, require_hash, sha256

METHODS = ["degraded","native","A_pool","B_stride"]
PAIR = "TaskTok/experiments/seg/voc2012/pascalvoc-seg-mixb"
LABELS = "voc/VOCdevkit/VOC2012/SegmentationClass"
CLASSES = "background aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
def cmatrix(mask,p):
    valid=(mask>=0)&(mask<21)
    assert p.shape==mask.shape and valid.any()
    return np.bincount(mask[valid].astype(np.int64)*21+p[valid].astype(np.int64),minlength=441).reshape(21,21)
def miou(cm):
    cm=np.asarray(cm,dtype=np.float64); d=np.diagonal(cm,axis1=-2,axis2=-1); u=cm.sum(-1)+cm.sum(-2)-d
    i=np.divide(d,u,out=np.zeros_like(d),where=u>0)
    return 100*(i.sum(-1)/(u>0).sum(-1))
def image_iou(cm):
    d=np.diag(cm); present=cm.sum(1)>0; u=cm.sum(1)+cm.sum(0)-d
    return float((d[present]/u[present]).mean())


def read_pair(pipe,sid,resolve):
    gt=Image.open(resolve(f"{PAIR}/gt/{sid}.png")).convert("RGB")
    lq=Image.open(resolve(f"{PAIR}/lq/{sid}.png")).convert("RGB")
    assert gt.size==lq.size
    mask=np.asarray(Image.open(resolve(f"{LABELS}/{sid}.png")).resize(gt.size,Image.Resampling.NEAREST)).copy()
    assert set(np.unique(mask))<=set(range(21))|{255} and (mask<21).any()
    return pipe.tensor(gt),pipe.tensor(lq),mask

def confirmation_resolver(pipe,directory):
    directory=Path(directory).resolve()
    manifest_path=directory/"confirmation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Independent confirmation_manifest.json missing. Do not substitute screen images or regenerate arbitrary degradation.")
    manifest=json.loads(manifest_path.read_text())
    assert manifest["split_sha256"]==pipe.contract["split_sha256"]
    assert manifest["source_commit"]==pipe.contract["source_commit"]
    assert manifest["degradation"]=="Mix-B"
    assert manifest["ids"]==pipe.split["confirmation_reserved"]
    assert isinstance(manifest.get("provenance"),str) and manifest["provenance"].strip()
    files=manifest["files"]
    required=[rel for sid in manifest["ids"] for rel in [f"{PAIR}/gt/{sid}.png",f"{PAIR}/lq/{sid}.png",f"{LABELS}/{sid}.png"]]
    assert set(required)<=set(files)
    # Validate ALL paths before first held-out inference.
    for rel in required:
        if not (directory/rel).is_file():raise FileNotFoundError(directory/rel)
    def resolve(rel):
        return require_hash(directory/rel,files[rel])
    return resolve,sha256(manifest_path),manifest["provenance"]

def save_json(path,obj):
    path=Path(path); tmp=path.with_suffix(".tmp"); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); tmp.replace(path)

def evaluate(pipe,label,ids,resolve,out,identity):
    out=Path(out); raw=out/"raw"; raw.mkdir(parents=True,exist_ok=True)
    contract=dict(label=label,ids=ids,methods=METHODS,selection=pipe.selection,source_commit=pipe.contract["source_commit"],asset_identity=identity,device=str(pipe.device),torch_version=__import__("torch").__version__,gpu=__import__("torch").cuda.get_device_name(pipe.device) if pipe.device.type=="cuda" else "CPU")
    cp=out/"evaluation_contract.json"
    if cp.exists():assert json.loads(cp.read_text())==contract,"Resume contract mismatch"
    else:save_json(cp,contract)
    for i,sid in enumerate(tqdm(ids,desc=label)):
        dest=raw/f"{sid}.npz"
        if not dest.exists():
            g,l,mask=read_pair(pipe,sid,resolve)
            ref=g[0].permute(1,2,0).cpu().numpy()
            cm=[];fi=[]
            for method in METHODS:
                y=pipe.restore(l,method); est=y[0].permute(1,2,0).cpu().numpy()
                cm.append(np.stack([cmatrix(mask,pipe.predict(y,e)) for e in ("A","B")]))
                fi.append([float(np.mean((est.astype(np.float64)-ref.astype(np.float64))**2)),float(structural_similarity(ref,est,data_range=1.,channel_axis=2))])
            tmp=dest.with_suffix(".tmp.npz");np.savez_compressed(tmp,cm=np.stack(cm),fidelity=np.array(fi));tmp.replace(dest)
        save_json(out/"status.json",dict(status="RUNNING",completed=i+1,planned=len(ids)))
    records=[]
    for sid in ids:
        with np.load(raw/f"{sid}.npz",allow_pickle=False) as z:records.append((z["cm"],z["fidelity"]))
    cm=np.stack([x[0] for x in records]);fi=np.stack([x[1] for x in records]).mean(0)
    point=miou(cm.sum(0));ret=(point-point[0])/(point[1]-point[0]) if np.all(point[1]>point[0]) else np.full_like(point,np.nan)
    table=pd.DataFrame([dict(method=m,n=len(ids),miou_A=point[i,0],miou_B=point[i,1],PSNR=-10*np.log10(max(fi[i,0],1e-12)),SSIM=fi[i,1],retention_A=ret[i,0],retention_B=ret[i,1]) for i,m in enumerate(METHODS)])
    table.to_csv(out/"summary.csv",index=False)
    rng=np.random.default_rng(20261209+123); n=len(ids)
    boot=np.empty((10000,len(METHODS),2))
    for i in range(len(boot)):boot[i]=miou(cm[rng.integers(0,n,n)].sum(0))
    rows=[]
    for j in (1,0,2):
        delta=point[3]-point[j]; lo,hi=np.percentile(boot[:,3]-boot[:,j],[2.5,97.5],axis=0)
        for e,name in enumerate(("A","B")):
            rows.append(dict(a="B_stride",b=METHODS[j],evaluator=name,delta_pp=delta[e],CI95_low=lo[e],CI95_high=hi[e]))
    pd.DataFrame(rows).to_csv(out/"contrasts.csv",index=False)
    pooled=cm.sum(0);d=np.diagonal(pooled,axis1=-2,axis2=-1);u=pooled.sum(-1)+pooled.sum(-2)-d
    iou=np.divide(100*d,u,out=np.full(d.shape,np.nan),where=u>0)
    pd.DataFrame([dict(method=m,evaluator=e,class_name=c,IoU=iou[i,j,k]) for i,m in enumerate(METHODS) for j,e in enumerate(("A","B")) for k,c in enumerate(CLASSES)]).to_csv(out/"per_class.csv",index=False)
    individual=np.array([[[image_iou(x) for x in mm] for mm in im] for im in cm])
    delta=individual-individual[:,1:2]
    pd.DataFrame([dict(method=m,evaluator=e,harm_pct=100*(delta[:,i,j]<=-.05).mean(),benefit_pct=100*(delta[:,i,j]>=.05).mean()) for i,m in enumerate(METHODS) for j,e in enumerate(("A","B"))]).to_csv(out/"harm.csv",index=False)
    np.savez_compressed(out/"aggregate.npz",ids=np.array(ids),methods=np.array(METHODS),cm=cm,fidelity=np.stack([x[1] for x in records]))
    save_json(out/"status.json",dict(status="COMPLETE",completed=n,planned=n))
    print(table.to_string(index=False)); return table

def replay(pipe,out):
    ids=pipe.split["development"]
    _,l,_=read_pair(pipe,ids[0],pipe.checked)
    print("Parity:",pipe.parity(l))
    table=evaluate(pipe,"development",ids,pipe.checked,out,pipe.contract["manifest_sha256"])
    # Actual 3k checkpoint values, not rounded values from narrative.
    expected=pd.read_csv(PROJECT/"results/dev_learning_curve.csv")
    target={"native":[64.6047611126,62.0783479444],"degraded":[21.9952584493,22.2701094988]}
    for k in ("A_pool","B_stride"):
        target[k]=expected[(expected.kind==k)&(expected.step==3000)][["miou_A","miou_B"]].iloc[0].tolist()
    diffs={m:(table.set_index("method").loc[m,["miou_A","miou_B"]].to_numpy(float)-v).tolist() for m,v in target.items()}
    passed=max(abs(x) for v in diffs.values() for x in v)<=.5
    save_json(Path(out)/"replay_gate.json",dict(passed=passed,delta_pp=diffs))
    if not passed:raise RuntimeError("Development replay mismatch; stop before confirmation")
    return table

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--assets",required=True);parser.add_argument("--repo",default=str(PROJECT.parent/"TaskTok"))
    parser.add_argument("--out",default="evaluation_output");parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--confirmation-dir");parser.add_argument("--confirm",action="store_true")
    args=parser.parse_args()
    if args.confirm and not args.confirmation_dir:parser.error("--confirm requires --confirmation-dir")
    pipe=Pipeline(args.assets,args.repo,args.device); out=Path(args.out)
    replay(pipe,out/"dev_replay")
    if args.confirm:
        resolve,digest,provenance=confirmation_resolver(pipe,args.confirmation_dir)
        print("Confirmation provenance:",provenance)
        evaluate(pipe,"confirmation",pipe.split["confirmation_reserved"],resolve,out/"confirmation",digest)
    else:
        print("Confirmation remains locked. Development replay only.")

if __name__=="__main__": main()
