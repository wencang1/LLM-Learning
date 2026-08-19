#!/usr/bin/env python3
import os, time
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

def main():
    backend="nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)
    rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ.get("LOCAL_RANK",0))
    device=torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if device.type=="cuda": torch.cuda.set_device(device)
    torch.manual_seed(1234)  # identical initialization
    model=nn.Sequential(nn.Linear(1024,2048),nn.GELU(),nn.Linear(2048,1024)).to(device)
    model=DDP(model,device_ids=[local] if device.type=="cuda" else None)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    steps,warmup,batch=100,10,32
    times=[]
    for step in range(steps):
        # rank-specific data, deterministic by step/rank
        g=torch.Generator(device="cpu").manual_seed(10_000*step+rank)
        x=torch.randn(batch,1024,generator=g).to(device)
        target=torch.sin(x)
        if device.type=="cuda": torch.cuda.synchronize()
        t0=time.perf_counter()
        loss=(model(x)-target).square().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if device.type=="cuda": torch.cuda.synchronize()
        if step>=warmup: times.append(time.perf_counter()-t0)
    value=torch.tensor([loss.detach(),sum(times),len(times)],device=device)
    dist.all_reduce(value)
    if rank==0:
        mean_loss=value[0].item()/world
        mean_step=value[1].item()/value[2].item()
        print({"world_size":world,"mean_final_loss":mean_loss,"mean_step_seconds":mean_step,
               "samples_per_second":batch*world/mean_step})
    dist.destroy_process_group()

if __name__=="__main__": main()
