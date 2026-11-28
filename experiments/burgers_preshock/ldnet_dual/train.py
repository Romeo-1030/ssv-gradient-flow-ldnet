"""Matched three-frame LDNet training; this module only opens calibration data."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from model import LDNet

HERE = Path(__file__).resolve().parent
ARMS = ("raw", "ssv")
SEEDS = (37011, 37012, 37013)
STEPS, BATCH, POINTS, INTERVAL = 1600, 24, 32, 200


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, obj):
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    stage.replace(path)


class Calibration:
    def __init__(self, path, device):
        with np.load(path, allow_pickle=False) as z:
            self.ids = set(z["ids"].tolist())
            self.frames, self.charts, self.clean, self.times = (
                torch.tensor(z[k], device=device, dtype=torch.float32)
                for k in ("frames", "charts", "clean_third", "times"))
            eligible = z["eligible"].astype(bool)
        counts = eligible.sum(axis=1)
        if np.any(counts < 1) or not np.array_equal(eligible, np.arange(len(self.times)) < counts[:,None]):
            raise ValueError("Expected a nonempty contiguous smooth-time prefix for each trajectory")
        self.last = torch.as_tensor(counts-1, device=device)
        self.grid = torch.linspace(-6, 6, self.clean.shape[-1], device=device)
        self.device = device

    def example(self, rows, progress, jitter):
        """Exact interpolation on discrete characteristics at sampled off-grid locations."""
        upper = self.last[rows]
        wanted = self.times[0] + (self.times[upper]-self.times[0])*progress
        tick = torch.minimum(torch.searchsorted(self.times, wanted), upper)
        t, frames, charts, clean = self.times[tick], self.frames[rows], self.charts[rows], self.clean[rows]
        has = charts[:,:,0] > .5
        center = charts[:,:,1] + charts[:,:,2]*t[:,None]
        fractions = (torch.arange(POINTS,device=self.device)[None,None,:]+jitter)/POINTS
        across = -6 + 12*fractions[:,0,:]
        local = (center[:,:,None] + .16*(2*fractions[:,1:,:]-1)).clamp(-6,6)
        x = torch.cat([across[:,None,:], local],dim=1).flatten(1)
        advected = self.grid[None,:]+(t-.16)[:,None]*clean
        j = torch.searchsorted(advected.contiguous(),x.contiguous()).clamp(1,len(self.grid)-1)
        xl, xr = advected.gather(1,j-1), advected.gather(1,j)
        mix = ((x-xl)/(xr-xl).clamp_min(1e-9)).clamp(0,1)
        truth = torch.lerp(clean.gather(1,j-1), clean.gather(1,j), mix).reshape(-1,3,POINTS)
        denom = torch.cat([truth[:,:1,:],truth[:,1:,:]-charts[:,:,2,None]],dim=1).square().mean(-1)
        amplitude = frames[:,0].abs().amax(-1)
        denom = torch.maximum(denom, (.02*amplitude[:,None]).square()).clamp_min(1e-10)
        weights = torch.cat([torch.ones_like(has[:,:1]),has],dim=1).float()
        return (frames, charts, t, x), truth, (weights/weights.sum(-1,keepdim=True))/denom


def errors(model, batch):
    args, truth, weights = batch
    estimate = model(*args).reshape_as(truth)
    return ((estimate-truth).square().mean(-1)*weights).sum(-1)


@torch.no_grad()
def validation(model, batches):
    model.eval()
    loss = torch.cat([errors(model,b) for b in batches]).mean().item()
    model.train()
    return loss


def make_validation(data):
    batches = []
    for progress in (.35,.65,.85,.99):
        for rows in torch.arange(len(data.frames),device=data.device).split(BATCH):
            place = torch.full((len(rows),),progress,device=data.device)
            mid = torch.full((len(rows),3,POINTS),.5,device=data.device)
            batches.append(data.example(rows,place,mid))
    return batches


def train(out, device_name):
    device = torch.device(device_name)
    torch.set_num_threads(2)
    if device.type=="cuda":
        torch.set_float32_matmul_precision("high")
    train_data, valid_data = (Calibration(out/(split+".npz"),device) for split in ("train","valid"))
    if train_data.ids & valid_data.ids or len(train_data.ids)!=96 or len(valid_data.ids)!=32:
        raise ValueError("Calibration IDs do not match the study")
    validation_batches = make_validation(valid_data)
    provenance = {name:digest(HERE/name) for name in ("model.py","train.py","PROTOCOL.md","data.py")}
    provenance.update({split:digest(out/(split+".npz")) for split in ("train","valid")})
    timings = {}
    print(f"Device {device} {torch.cuda.get_device_name() if device.type=='cuda' else ''}",flush=True)
    job_start = time.perf_counter()
    for index, seed in enumerate(SEEDS):
        for arm in ARMS:
            dest = out/arm
            dest.mkdir(exist_ok=True)
            final = dest/f"seed{index}.pt"
            track = dest/f"seed{index}.json"
            if final.exists() and track.exists():
                saved = torch.load(final,map_location="cpu",weights_only=True)
                if saved["provenance"]!=provenance or saved["seed"]!=seed or saved["arm"]!=arm:
                    raise ValueError(f"Stale result: {final}")
                timings[f"{arm}{index}"]=json.loads(track.read_text())["seconds"]
                continue
            torch.manual_seed(seed)
            generator = torch.Generator(device=device).manual_seed(seed+9000)
            model = LDNet(arm).to(device)
            opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=1e-5)
            lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00015)
            best, best_step, best_state = math.inf, 0, None
            history = []
            start = time.perf_counter()
            for step in range(1,STEPS+1):
                r = torch.randint(len(train_data.frames),(BATCH,),generator=generator,device=device)
                fraction = torch.rand(BATCH,generator=generator,device=device)
                # Half stratify towards near the end of each smooth trajectory.
                fraction[::2] = 1-.45*fraction[::2].square()
                jitter = torch.rand((BATCH,3,POINTS),generator=generator,device=device)
                loss = errors(model,train_data.example(r,fraction,jitter)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
                lr.step()
                if step==50 or step%INTERVAL==0:
                    current = float(loss.detach())
                    if not math.isfinite(current):
                        raise FloatingPointError(f"Nonfinite loss at {arm}/{index}/{step}")
                    sec = time.perf_counter()-start
                    msg=f"{arm} seed {index+1}/3 step {step}/{STEPS} loss {current:.5g} {sec/step:.5f} s/step"
                    if step%INTERVAL==0:
                        val=validation(model,validation_batches)
                        if not math.isfinite(val):
                            raise FloatingPointError("Nonfinite validation loss")
                        history.append(dict(step=step,validation=val,training=current))
                        if val < best:
                            best, best_step = val, step
                            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                        msg+=f" valid {val:.5g}"
                    print(msg,flush=True)
            elapsed=time.perf_counter()-start
            tmp=final.with_suffix(".tmp")
            checkpoint=dict(state=best_state, arm=arm,seed=seed,best_step=best_step,
                            val=best,provenance=provenance)
            torch.save(checkpoint,tmp)
            tmp.replace(final)
            save_json(track,dict(seed=seed,arm=arm,best_step=best_step,val=best,seconds=elapsed,
                      history=history,parameters=sum(p.numel() for p in model.parameters())))
            timings[f"{arm}{index}"]=elapsed
            print(f"Finished {arm}/{index} in {elapsed:.1f}s, selected step {best_step}",flush=True)
    names=[f"{arm}/seed{i}.pt" for i in range(3) for arm in ARMS]
    save_json(out/"frozen.json",dict(checkpoints={name:digest(out/name) for name in names},
              test_sha256=digest(out/"test.npz"), inputs=provenance,seconds=timings,
              elapsed=time.perf_counter()-job_start,torch=str(torch.__version__),device=str(device)))
    print("Frozen six validation-selected models before scoring",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=HERE/"results")
    ap.add_argument("--device",choices=["cpu","cuda"],default="cuda" if torch.cuda.is_available() else "cpu")
    args=ap.parse_args()
    train(args.out,args.device)
