#!/usr/bin/env python3
import argparse, json

p=argparse.ArgumentParser(description="LLM persistent training state estimator")
p.add_argument("--params-b", type=float, required=True)
p.add_argument("--world-size", type=int, default=1)
p.add_argument("--strategy", choices=["ddp","zero1","zero2","zero3"], default="ddp")
p.add_argument("--activation-gib", type=float, default=0.0)
p.add_argument("--overhead", type=float, default=1.15)
a=p.parse_args()

parts={"bf16_weights":2,"bf16_grads":2,"fp32_master":4,"adam_m_v":8}
div={
 "ddp": {k:1 for k in parts},
 "zero1":{"bf16_weights":1,"bf16_grads":1,"fp32_master":a.world_size,"adam_m_v":a.world_size},
 "zero2":{"bf16_weights":1,"bf16_grads":a.world_size,"fp32_master":a.world_size,"adam_m_v":a.world_size},
 "zero3":{k:a.world_size for k in parts},
}[a.strategy]
n=a.params_b*1e9
detail={k:n*parts[k]/div[k]/2**30 for k in parts}
out={"assumptions":{"params_b":a.params_b,"world_size":a.world_size,"strategy":a.strategy},
     "persistent_detail_GiB_per_rank":detail,
     "persistent_total_GiB_per_rank":sum(detail.values()),
     "estimated_with_activation_and_overhead_GiB_per_rank":(sum(detail.values())+a.activation_gib)*a.overhead,
     "warning":"Excludes temporary gathers, buckets, fragmentation and framework-specific buffers; calibrate with profiler."}
print(json.dumps(out,indent=2))
