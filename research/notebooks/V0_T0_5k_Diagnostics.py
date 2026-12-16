# V0-T0 5k diagnostics | append as ONE cell to the existing Kaggle session.
# No training, no new dependencies, no modification of original checkpoints.
DIAG_N = 100               # set 10 only for smoke test; 100 for full dev diagnostic
DIAG_EXAMPLES = 6
DIAG_BOOT = 2000
DIAG_NOISE_SEED = 72631

import gc, json, zipfile, time
from pathlib import Path
from datetime import datetime, timezone
from IPython.display import display, FileLink

@torch.no_grad()
def run_v0_diagnostics():
    assert step_done == 5000 and rows[-1]['step'] == 5000
    assert len(DEV_CACHE) == len(DEV) == 100 and set(DEV_CACHE) == set(DEV)
    assert 1 <= DIAG_N <= 100 and DIAG_BOOT >= 100
    assert set(DEV).isdisjoint(split['screen']) and set(DEV).isdisjoint(split['confirmation_reserved'])
    assert sum(p.numel() for p in m.parameters()) == 3545312
    assert all(not p.requires_grad for b in BASES for p in b.parameters())
    # Verify actual in-memory weights against the saved 5k checkpoint; never reload into m.
    ck_path = OUT/'weights'/'step_5000.pt'
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)  # own checkpoint created in this session
    assert ck['step'] == 5000
    assert set(ck['model']) == set(m.state_dict())
    assert all(torch.equal(v.detach().cpu(), ck['model'][k]) for k,v in m.state_dict().items()), 'Live model differs from step_5000'
    del ck
    ids = list(DEV[:DIAG_N]); examples = set(ids[:min(DIAG_EXAMPLES,len(ids))])
    root = OUT.parent/(OUT.name+'_diagnostics_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    root.mkdir(); (root/'raw').mkdir(); (root/'examples').mkdir()
    start = time.monotonic()
    names = ['teacher_native','interp_010','interp_025','interp_050','interp_075','student_native',
             'noise_025','noise_050','noise_100','teacher_direct','student_direct',
             'oracle_global','oracle_channel']
    def js(name,obj):
        p=root/name; q=p.with_suffix('.tmp'); q.write_text(json.dumps(obj,indent=2,allow_nan=False)); q.replace(p)
    js('protocol.json',dict(step=5000,checkpoint_sha256=sha(ck_path),ids=ids,seed=SEED,noise_seed=DIAG_NOISE_SEED,
       methods=names,source_commit=COMMIT,precision='fp32',bootstrap=DIAG_BOOT,screen_opened=0,confirmation_opened=0,
       interpolation='teacher + alpha*(student-teacher)',noise='one seeded Gaussian direction per patch, rescaled to same per-patch MAE as interpolation',
       oracle='per-patch teacher moments; not deployable performance',fidelity='same unclipped pooled-image MSE PSNR and mean SSIM as T0',
       latent_stats='channel/token metrics equally weighted across patches; downstream image-weighted confusion matrices',
       train_eval_distribution='not tested by this cell',example_ids=sorted(examples)))
    modes=[(b,b.training) for b in [m,*BASES]]
    cpu_rng=torch.random.get_rng_state(); cuda_rng=torch.cuda.get_rng_state_all()
    for b,_ in modes: b.eval()
    gc.collect(); torch.cuda.empty_cache()
    error=None
    # Capture attention maps from the actual pre-LN Q/K tensors using native projection weights.
    attn_buf=[]
    def attention_hook(mod,args):
        q,k,_=args; h=mod.num_heads; d=mod.embed_dim//h
        wq,wk,_=mod.in_proj_weight.chunk(3,dim=0)
        bq,bk,_=mod.in_proj_bias.chunk(3,dim=0)
        q=F.linear(q.float(),wq.float(),bq.float()).reshape(q.shape[0],q.shape[1],h,d).transpose(1,2)
        k=F.linear(k.float(),wk.float(),bk.float()).reshape(k.shape[0],k.shape[1],h,d).transpose(1,2)
        a=(q@k.transpose(-1,-2)/d**.5).softmax(-1)
        attn_buf.append(a.detach().cpu().numpy())  # [patch,head,query,spatial]
    def direct(z):
        # Ablation: bypass token predictor, decode pre-refinement latent directly.
        out=F.interpolate(tt.decoder(z),size=(512,512),mode='bicubic',align_corners=False)
        assert out.shape==(1,3,512,512) and torch.isfinite(out).all()
        return out
    def readout(z, bypass=False):
        if bypass: return direct(z), np.nan
        mixed,_,k,_,_=pred(z,task_id=2)
        assert mixed.shape==z.shape and torch.isfinite(mixed).all()
        assert int(k.item())==24, f'Unexpected K: {k}'
        y=F.interpolate(tt.decoder(mixed),size=(512,512),mode='bicubic',align_corners=False)
        assert y.shape==(1,3,512,512) and torch.isfinite(y).all()
        return y,int(k.item())
    def affine(s,t,dims):
        sm=s.mean(dims,keepdim=True); tm=t.mean(dims,keepdim=True)
        ss=s.std(dims,keepdim=True,unbiased=False); ts=t.std(dims,keepdim=True,unbiased=False)
        return (s-sm)/ss.clamp_min(1e-6)*ts+tm
    def variants(t,s,idx,pidx):
        delta=s-t
        gen=torch.Generator(device='cpu').manual_seed(DIAG_NOISE_SEED+100003*idx+pidx)
        n=torch.randn(t.shape,generator=gen,dtype=torch.float32).to(t.device)
        n=n/n.abs().mean().clamp_min(1e-12)*delta.abs().mean()
        return [t,t+.1*delta,t+.25*delta,t+.5*delta,t+.75*delta,s,
                t+.25*n,t+.5*n,t+n,t,s,affine(s,t,(1,2,3)),affine(s,t,(-1,))]
    # Per-image diagnostic is atomic. Original OUT files are read-only.
    def get_one(sid,idx):
        lp,zref,meta,g,mask,cm0,fi0,cmlq,filq=DEV_CACHE[sid]
        attn_buf.clear(); handle=m.ca.register_forward_pre_hook(attention_hook)
        try:
            zs=torch.cat([m(x.to(DEVICE)) for x in lp.split(1)])
        finally: handle.remove()
        zt=zref.to(DEVICE); assert zs.shape==zt.shape and torch.isfinite(zs).all()
        tiles=[[] for _ in names]; latent=[]; ks=[]
        for pidx,(t,s) in enumerate(zip(zt.split(1),zs.split(1))):
            vv=variants(t,s,idx,pidx); local=[]; kval=[]
            for j,z in enumerate(vv):
                assert torch.isfinite(z).all()
                img,k=readout(z,bypass=names[j].endswith('_direct'))
                tiles[j].append(img.cpu()); kval.append(k)
                local.append([float((z-t).abs().mean()),float(F.cosine_similarity(z.squeeze(2).transpose(1,2),t.squeeze(2).transpose(1,2),dim=-1).mean())])
            latent.append(local); ks.append(kval)
        cms=[]; fidelity=[]; visual={}
        for j,name in enumerate(names):
            im=merge(torch.cat(tiles[j]).to(DEVICE),meta)
            assert im.shape==g.shape and torch.isfinite(im).all(),(name,im.shape,g.shape)
            cm,fi,pa,pb=tile_metrics(im,g.to(DEVICE),mask)
            cms.append(cm); fidelity.append(fi)
            if sid in examples and name in ['teacher_native','student_native','interp_025','interp_050','noise_050','student_direct','oracle_channel']:
                visual[name]=im.cpu()
                if name in ('teacher_native','student_native'): visual[name+'_predA']=pa
        # Attention entropy per head/query; query cosine similarity excludes diagonal.
        a=np.concatenate(attn_buf,axis=0); assert a.shape[0]==len(lp)
        entropy=-(a*np.log(np.maximum(a,1e-30))).sum(-1)/np.log(a.shape[-1])
        attn_mean=a.mean(1); norms=np.linalg.norm(attn_mean,axis=-1,keepdims=True)
        v=attn_mean/np.maximum(norms,1e-12); sim=v@v.transpose(0,2,1)
        off=(sim.sum((1,2))-np.trace(sim,axis1=1,axis2=2))/(64*63)
        err=(zs-zt).abs().squeeze(2).cpu().numpy() # patch,channel,token
        tmp=root/'raw'/f'{sid}.tmp.npz'
        np.savez_compressed(tmp,cm=np.stack(cms),fidelity=np.asarray(fidelity),
          latent=np.asarray(latent),k=np.asarray(ks),native_cm=cm0,lq_cm=cmlq,native_fidelity=fi0,lq_fidelity=filq,
          teacher=zt.cpu().numpy(),student=zs.cpu().numpy(),token_mae=err.mean(1),channel_mae=err.mean(2),
          attention_entropy=entropy,attention_query_cosine=off,attention_map_mean=attn_mean)
        tmp.replace(root/'raw'/f'{sid}.npz')
        return visual
    def save_examples(sid,visual,old_models):
        if not visual: return
        g,l,mask,lp,meta=dev_item(sid)
        panels={'GT':g.cpu(),'LQ':l.cpu()}
        for name,old in old_models.items():
            panels[name]=merge(torch.cat([decode(old(x.to(DEVICE))).cpu() for x in lp.split(1)]).to(DEVICE),meta).cpu()
        panels.update({k:v for k,v in visual.items() if not k.endswith('_predA')})
        # Save exact decoded float range in raw metrics; clamp for display only.
        n=len(panels)+3; fig,ax=plt.subplots((n+3)//4,4,figsize=(16,4*((n+3)//4))); ax=np.ravel(ax)
        for j,(name,img) in enumerate(panels.items()):
            ax[j].imshow(img[0].permute(1,2,0).numpy().clip(0,1)); ax[j].set_title(name); ax[j].axis('off')
        for j,(name,p) in enumerate([('GT segmentation',mask),('Teacher pred A',visual['teacher_native_predA']),('Student pred A',visual['student_native_predA'])],start=len(panels)):
            ax[j].imshow(np.ma.masked_where(p==255,p),cmap='tab20',vmin=0,vmax=20,interpolation='nearest'); ax[j].set_title(name); ax[j].axis('off')
        for a in ax[n:]: a.axis('off')
        fig.tight_layout(); fig.savefig(root/'examples'/f'{sid}.jpg',dpi=110); plt.close(fig)
    def summarize():
        done=[sid for sid in ids if (root/'raw'/f'{sid}.npz').exists()]
        if not done: return done,None
        # Copy data out of the npz context; no pickle.
        data=[]
        for sid in done:
            with np.load(root/'raw'/f'{sid}.npz',allow_pickle=False) as f: data.append({k:f[k] for k in f.files})
        cms=np.stack([d['cm'] for d in data]) # image,method,evaluator,class,class
        fidelity=np.stack([d['fidelity'] for d in data]).mean(0)
        latent=np.stack([d['latent'].mean(0) for d in data]).mean(0)
        baseline=np.stack([d['lq_cm'] for d in data]); teacher_cm=np.stack([d['native_cm'] for d in data])
        scores=miou(cms.sum(0)); base=miou(baseline.sum(0)); ref=miou(teacher_cm.sum(0))
        # Paired image bootstrap, using the exact dataset-level mIoU function.
        rng=np.random.default_rng(DIAG_NOISE_SEED); boot=[]
        for _ in range(DIAG_BOOT):
            ix=rng.integers(0,len(done),len(done)); boot.append(miou(cms[ix].sum(0)))
        boot=np.asarray(boot); records=[]; student_idx=names.index('student_native')
        for j,name in enumerate(names):
            ci=np.percentile(boot[:,j]-boot[:,student_idx],[2.5,97.5],axis=0)
            records.append(dict(method=name,miou_A=float(scores[j,0]),miou_B=float(scores[j,1]),
              delta_student_A=float(scores[j,0]-scores[student_idx,0]),delta_student_B=float(scores[j,1]-scores[student_idx,1]),
              CI_A_low=float(ci[0,0]),CI_A_high=float(ci[1,0]),CI_B_low=float(ci[0,1]),CI_B_high=float(ci[1,1]),
              PSNR=float(-10*np.log10(max(fidelity[j,0],1e-12))),SSIM=float(fidelity[j,1]),MAE_to_teacher=float(latent[j,0]),cosine=float(latent[j,1])))
        table=pd.DataFrame(records); table.to_csv(root/'diagnostic_summary.csv',index=False)
        pairs=[('interp_025','noise_025'),('interp_050','noise_050'),('student_native','noise_100'),
               ('teacher_native','teacher_direct'),('student_native','student_direct'),
               ('oracle_global','student_native'),('oracle_channel','student_native')]
        comparisons=[]
        for a,b in pairs:
            j,k=names.index(a),names.index(b); d=scores[j]-scores[k]; ci=np.percentile(boot[:,j]-boot[:,k],[2.5,97.5],axis=0)
            comparisons.append(dict(a=a,b=b,delta_A=float(d[0]),delta_B=float(d[1]),A_low=float(ci[0,0]),A_high=float(ci[1,0]),B_low=float(ci[0,1]),B_high=float(ci[1,1])))
        pd.DataFrame(comparisons).to_csv(root/'paired_comparisons.csv',index=False)
        token=np.concatenate([d['token_mae'] for d in data]); channel=np.concatenate([d['channel_mae'] for d in data]); ent=np.concatenate([d['attention_entropy'] for d in data]); sim=np.concatenate([d['attention_query_cosine'] for d in data]); aa=np.concatenate([d['attention_map_mean'] for d in data])
        ts=np.concatenate([d['teacher'] for d in data]).squeeze(2); ss=np.concatenate([d['student'] for d in data]).squeeze(2)
        for name,arr,axis in [('token',token,(0,1)),('channel',channel,(0,2))]:
            pd.DataFrame(dict(index=np.arange(64),mae=arr.mean(0),teacher_mean=ts.mean(axis),student_mean=ss.mean(axis),teacher_std=ts.std(axis),student_std=ss.std(axis))).to_csv(root/f'{name}_stats.csv',index=False)
        js('attention_summary.json',dict(normalized_entropy_mean=float(ent.mean()),entropy_by_head=ent.mean((0,2)).tolist(),mean_off_diagonal_query_cosine=float(sim.mean()),mean_max_attention=float(aa.max(-1).mean()),notes='Descriptive, not proof of collapse'))
        # Replay must match original raw 5k on the SAME subset, not full-set aggregate.
        with np.load(OUT/'raw'/'eval_5000.npz',allow_pickle=False) as old:
            lookup={str(s):i for i,s in enumerate(old['ids'])}; expected=miou(old['cm'][[lookup[s] for s in done]].sum(0))
        replay=dict(teacher_actual=scores[0].tolist(),teacher_expected=ref.tolist(),student_actual=scores[student_idx].tolist(),student_expected=expected.tolist(),degraded=base.tolist())
        replay['passed']=bool(np.max(np.abs(scores[0]-ref))<=.5 and np.max(np.abs(scores[student_idx]-expected))<=.5)
        js('replay.json',replay)
        fig,axs=plt.subplots(2,2,figsize=(13,9)); alpha=[0,.1,.25,.5,.75,1]; jj=[0,1,2,3,4,5]
        for k,label in enumerate(['A','B']):
            axs[0,0].plot(alpha,scores[jj,k],marker='o',label=label+' student direction'); axs[0,0].plot([0,.25,.5,1],scores[[0,6,7,8],k],marker='x',linestyle='--',label=label+' noise')
        axs[0,0].set(xlabel='alpha',ylabel='mIoU (%)',title='Readout sensitivity'); axs[0,0].legend()
        axs[0,1].bar(np.arange(64),token.mean(0)); axs[0,1].set(title='Token-wise MAE',xlabel='Token')
        axs[1,0].bar(np.arange(64),channel.mean(0)); axs[1,0].set(title='Channel-wise MAE',xlabel='Channel')
        axs[1,1].imshow(aa.mean(0),aspect='auto'); axs[1,1].set(title='Mean cross-attention map',xlabel='Spatial token',ylabel='Latent query')
        fig.tight_layout(); fig.savefig(root/'diagnostic_curves.png',dpi=150); plt.close(fig)
        display(table.round(4)); display(pd.DataFrame(comparisons).round(3)); print('Replay:',replay)
        return done,replay
    old_models={}
    try:
        # Only old checkpoints for the visualization subset; no training.
        for step in [1000,3000]:
            p=OUT/'weights'/f'step_{step}.pt'
            if p.exists() and examples:
                c=torch.load(p,map_location='cpu',weights_only=False)  # own local checkpoint
                assert c['step']==step
                old=V0(); old.load_state_dict(c['model'],strict=True); old_models[f'V0_{step}']=old.eval().requires_grad_(False).to(DEVICE); del c
        for idx,sid in enumerate(tqdm(ids,desc='V0 diagnostics')):
            if shutil.disk_usage(root).free<2*2**30: raise RuntimeError('Low disk space')
            vis=get_one(sid,idx)
            if sid in examples: save_examples(sid,vis,old_models)
            js('status.json',dict(status='RUNNING',completed=idx+1,planned=len(ids)))
        status='COMPLETE' if DIAG_N==100 else 'SMOKE_ONLY'
    except BaseException as e:
        error=repr(e); status='PARTIAL'; print(error)
    finally:
        old_models.clear()
        torch.random.set_rng_state(cpu_rng); torch.cuda.set_rng_state_all(cuda_rng)
        for b,mode in modes: b.train(mode)
        gc.collect(); torch.cuda.empty_cache()
        try:
            done,replay=summarize()
            if replay is not None and not replay['passed']: status='REPLAY_MISMATCH_DO_NOT_INTERPRET'
        except Exception as e:
            done=[s for s in ids if (root/'raw'/f'{s}.npz').exists()]; error=(error or '')+' SUMMARY: '+repr(e); status='SUMMARY_FAILED'
        js('status.json',dict(status=status,completed=len(done),planned=len(ids),error=error,elapsed_minutes=(time.monotonic()-start)/60))
        archive=Path(str(root)+'_report.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in root.rglob('*'):
                if p.is_file(): z.write(p,p.relative_to(root))
        print((root/'status.json').read_text()); print('REPORT:',archive); display(FileLink(str(archive)))
    return root

DIAG_OUT = run_v0_diagnostics()
