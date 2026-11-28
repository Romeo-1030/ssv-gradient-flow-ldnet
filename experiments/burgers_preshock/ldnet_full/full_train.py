"""Heat-budget, early-label-only LDNet training on every calibration IC each step."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from model_full import LDNet

HERE = Path(__file__).resolve().parent
SEEDS = [0, 1, 2, 3]
ARMS = ("raw", "ssv")
STEPS = 3000


def sha(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class Early:
    def __init__(self, path, split, device):
        with np.load(path, allow_pickle=False) as z:
            if set(z.files) != {"frames","charts","times","targets","prefix","ids","settings"}:
                raise ValueError(f"Unexpected calibration archive contents {z.files}")
            nics = 96 if split=="train" else 32
            if len(z["ids"])!=4*nics or len(set(z["ids"].tolist()))!=nics:
                raise ValueError("Unexpected number of calibration conditions")
            r2, r3 = (np.flatnonzero(z["prefix"]==p) for p in (2,3))
            if not np.array_equal(z["frames"][r2,1],z["frames"][r2,2]):
                raise ValueError("Two-frame row contains a later input")
            if split=="train":
                rows = np.r_[r2,r3,r3,r3]
                clocks = np.repeat([2,0,1,2],len(r2))
                importance = np.repeat([.5,1/6,1/6,1/6],len(r2)) / len(r2)
            else:
                rows,clocks = r2, np.full(len(r2),2)
                importance = np.full(len(r2),1/len(r2))
            def tensor(a):
                return torch.as_tensor(np.ascontiguousarray(a),dtype=torch.float32,device=device)
            self.frames,self.charts,self.times=(tensor(z[k][rows]) for k in ("frames","charts","times"))
            self.t = tensor(np.array([.04,.10,.16])[clocks])
            field=tensor(z["targets"][rows,clocks])
            self.row_weight=tensor(importance)
            self.ids=set(z["ids"].tolist())
            if (np.max(z["times"])>.160001 or not np.allclose(z["times"][r2], [.04,.10,.10])
                    or not np.allclose(z["times"][r3], [.04,.10,.16])):
                raise ValueError("Unexpected time anchor")
        B=len(rows)
        global_x=torch.linspace(-6,6,192,device=device).expand(B,-1)
        offsets=torch.linspace(-.16,.16,49,device=device)
        center=self.charts[:,:,1]+self.charts[:,:,2]*self.t[:,None]
        local=(center[:,:,None]+offsets).clamp(-6.,6.)
        self.x=torch.cat((global_x,local.flatten(1)),dim=1)
        idx=((self.x+6)*((field.shape[-1]-1)/12.)).clamp(0,field.shape[-1]-1)
        lo=idx.long().clamp_max(field.shape[-1]-2)
        self.y=torch.lerp(field.gather(1,lo),field.gather(1,lo+1),idx-lo)
        y0=self.y[:,:192]
        yl=self.y[:,192:].reshape(B,2,49)
        energy=torch.cat((y0.square().mean(1,keepdim=True),
                         (yl-self.charts[:,:,2,None]).square().mean(2)),dim=1)
        energy=torch.maximum(energy,(.02*self.frames[:,0].abs().amax(1,keepdim=True)).square()).clamp_min(1e-10)
        mask=torch.cat((torch.ones_like(energy[:,:1]),(self.charts[:,:,0]>.5).float()),dim=1)
        balance=mask/(mask.sum(1,keepdim=True)*energy)
        self.w=torch.cat((balance[:,:1].expand(-1,192)/192,
                          balance[:,1:,None].expand(-1,-1,49).reshape(B,-1)/49),1)


class FullLoss:
    def __init__(self, net, data):
        self.weight=data.row_weight
        g, h, v, windows, scales, clocks=[],[],[],[],[],[]
        with torch.no_grad():
            for row in torch.arange(len(data.t),device=data.t.device).split(12):
                args=(data.frames[row],data.charts[row],data.t[row])
                features=net.features(*args,observed_times=data.times[row])
                for bucket, value in zip((windows,scales,clocks),features):
                    bucket.append(value)
                prior, design=net.design(*args,data.x[row],observed_times=data.times[row])
                # Accumulate fixed geometric sums in double precision once.
                # The FP32 optimizer below differentiates the complete spatial loss.
                A=design.double()
                y=(data.y[row]-prior).double()
                w=data.w[row].double()
                weighted=A.transpose(1,2)*w[:,None,:]
                g.append(torch.bmm(weighted,A).float())
                h.append(torch.bmm(weighted,y[:,:,None]).squeeze(-1).float())
                v.append((y.square()*w).sum(1).float())
        self.inputs=tuple(torch.cat(parts) for parts in (windows,scales,clocks))
        self.G,self.h,self.v=(torch.cat(parts) for parts in (g,h,v))
        # Compare the compressed value and coefficient gradient to a direct field
        # sum at a deterministic nonzero prediction, including a local chart.
        n=min(9,len(data.t))
        rows=torch.linspace(0,len(data.t)-1,n,device=data.t.device).long()
        prior,A=net.design(data.frames[rows],data.charts[rows],data.t[rows],data.x[rows],observed_times=data.times[rows])
        coef=(.007*torch.cos(torch.arange(A.shape[-1],device=A.device).float()*.11))[None,:].expand(n,-1)
        residue=prior+torch.bmm(A,coef[:,:,None]).squeeze(-1)-data.y[rows]
        direct=(residue.square()*data.w[rows]).sum(1)
        refgrad=2*torch.bmm(A.transpose(1,2),(residue*data.w[rows])[:,:,None]).squeeze(-1)
        gc=torch.bmm(self.G[rows],coef[:,:,None]).squeeze(-1)
        loss=((gc-2*self.h[rows])*coef).sum(1)+self.v[rows]
        torch.testing.assert_close(loss,direct,rtol=3e-5,atol=2e-5)
        torch.testing.assert_close(2*(gc-self.h[rows]),refgrad,rtol=1e-4,atol=4e-5)
        self.check={"rows":n,"max_scaled_loss_difference":float(((loss-direct).abs()/(1+direct)).max()),
                    "max_scaled_gradient_difference":float(((2*(gc-self.h[rows])-refgrad).abs()/(1+refgrad.abs())).max())}

    def __call__(self, model):
        c=model.coefficients_from_features(*self.inputs)
        # Symmetric Gram matrix; avoid a second read of it in autograd.
        with torch.no_grad():
            gc=torch.bmm(self.G,c.detach().unsqueeze(-1)).squeeze(-1)
        base=((gc-2*self.h)*c.detach()).sum(1)+self.v
        delta=(2*(gc-self.h)*(c-c.detach())).sum(1)
        return ((base+delta)*self.weight).sum()


def cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def train_one(out, arm, seed, losses, sources, device):
    dest=out/arm
    dest.mkdir(exist_ok=True)
    stem=f"seed{seed}"
    final, record, resume=(dest/(stem+suffix) for suffix in (".pt",".json",".resume.pt"))
    if final.exists() and record.exists():
        old=torch.load(final,map_location="cpu",weights_only=True)
        if old["sources"]!=sources or old["seed"]!=seed or old["arm"]!=arm:
            raise ValueError(f"Changed run configuration: {final}")
        return
    torch.manual_seed(seed)
    if device.type=="cuda":
        torch.cuda.manual_seed_all(seed)
    model=LDNet(arm).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-6)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=1e-5)
    begin, best, best_step, best_state, hist, prior_seconds=1,math.inf,0,None,[],0.
    if resume.exists():
        saved=torch.load(resume,map_location=device,weights_only=True)
        if saved["sources"]!=sources or saved["seed"]!=seed or saved["arm"]!=arm:
            raise ValueError(f"Resume source mismatch: {resume}")
        model.load_state_dict(saved["state"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        begin=saved["step"]+1
        best,best_step,best_state,hist,prior_seconds=(saved[k] for k in ("best","best_step","best_state","history","seconds"))
        print(f"Resuming {arm}/{seed} at step {begin}",flush=True)
    tic=time.perf_counter()
    for step in range(begin,STEPS+1):
        opt.zero_grad(set_to_none=True)
        loss=losses["train"](model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step()
        sched.step()
        if step%10==0:
            with torch.no_grad():
                val=float(losses["valid"](model))
                tr=float(loss.detach())
            if not math.isfinite(val) or not math.isfinite(tr):
                raise FloatingPointError(f"{arm}/{seed}/{step} {tr}, {val}")
            hist.append([step,tr,val])
            if val<best:
                best,best_step,best_state=val,step,cpu_state(model)
            sec=prior_seconds+time.perf_counter()-tic
            if step in (10,50) or step%100==0:
                print(f"{arm} seed {seed} step {step}/{STEPS} train={tr:.6g} valid={val:.6g} {sec/step:.5f} s/step",flush=True)
            if step%250==0 and step<STEPS:
                write(resume,dict(sources=sources,seed=seed,arm=arm,state=cpu_state(model),opt=opt.state_dict(),
                      sched=sched.state_dict(),step=step,best=best,best_step=best_step,best_state=best_state,
                      history=hist,seconds=sec))
    sec=prior_seconds+time.perf_counter()-tic
    common=dict(arm=arm,seed=seed,sources=sources,step=best_step,validation=best)
    write(final,dict(**common,state=best_state))
    write(record,dict(**common,steps=STEPS,seconds=sec,history=hist,params=sum(p.numel() for p in model.parameters())))
    if resume.exists():
        resume.unlink()
    print(f"Completed {arm}/{seed} 3000 updates in {sec:.2f}s, selected {best_step}.",flush=True)


def main(out):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    src={f:sha(HERE/f) for f in ("model_full.py","full_train.py","observed.py","PROTOCOL.md")}
    src["ldnet_dual/model.py"]=sha(HERE.parent/"ldnet_dual/model.py")
    src.update({f"calib_{s}.npz":sha(out/f"calib_{s}.npz") for s in ("train","valid")})
    manifest=json.loads((out/"data_manifest.json").read_text())
    for split in ("train","valid"):
        if src[f"calib_{split}.npz"]!=manifest["splits"][split]["archive_sha256"]:
            raise ValueError(f"Calibration checksum mismatch for {split}")
    corpora={s:Early(out/f"calib_{s}.npz",s,device) for s in ("train","valid")}
    if corpora["train"].ids & corpora["valid"].ids:
        raise ValueError("Overlapping calibration IDs")
    print(f"Eight fits, {STEPS} full-batch updates each; {device}; TF32 off",flush=True)
    losses={}
    for a in ARMS:
        net=LDNet(a).to(device)
        losses[a]={s:FullLoss(net,d) for s,d in corpora.items()}
    write(out/"quadrature_check.json",{a:{s:d.check for s,d in ls.items()} for a,ls in losses.items()})
    for seed in SEEDS:
        for a in ARMS:
            train_one(out,a,seed,losses[a],src,device)
    weights={f"{a}/seed{i}.pt":sha(out/a/f"seed{i}.pt") for a in ARMS for i in SEEDS}
    write(out/"frozen.json",dict(seeds=SEEDS,checkpoints=weights,sources=src,test_sha256=sha(out/"test.npz"),
          data_manifest_sha256=sha(out/"data_manifest.json"),device=str(device),torch=str(torch.__version__)))
    print("Frozen all eight validation-selected models before scoring",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"results")
    main(parser.parse_args().out)
