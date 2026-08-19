#!/usr/bin/env python3
import json, os, platform, shutil, subprocess, sys

def run(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=15).strip()
    except Exception as e:
        return f"unavailable: {type(e).__name__}: {e}"

report = {
    "python": sys.version,
    "platform": platform.platform(),
    "cpu_count": os.cpu_count(),
    "host_ram": run(["bash","-lc","free -h | head -2"]),
    "disk": run(["bash","-lc","df -h . | tail -1"]),
    "nvidia_smi": run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version,pstate,power.limit", "--format=csv,noheader"]),
    "topology": run(["nvidia-smi", "topo", "-m"]),
}
try:
    import torch
    report["torch"] = {
        "version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "cudnn": torch.backends.cudnn.version(),
    }
    if torch.cuda.is_available():
        report["torch"]["devices"] = []
        for i in range(torch.cuda.device_count()):
            p=torch.cuda.get_device_properties(i)
            report["torch"]["devices"].append({
                "index":i,"name":p.name,"total_memory_GiB":round(p.total_memory/2**30,2),
                "compute_capability":f"{p.major}.{p.minor}",
                "multi_processor_count":p.multi_processor_count,
            })
        report["torch"]["bf16_supported"] = torch.cuda.is_bf16_supported()
        try: report["torch"]["nccl"] = torch.cuda.nccl.version()
        except Exception as e: report["torch"]["nccl"] = f"unavailable: {e}"
except Exception as e:
    report["torch"] = f"unavailable: {type(e).__name__}: {e}"

print(json.dumps(report, ensure_ascii=False, indent=2))
