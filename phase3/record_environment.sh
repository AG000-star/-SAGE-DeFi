#!/usr/bin/env bash
set -eu
mkdir -p phase3/environment
date -u +%Y-%m-%dT%H:%M:%SZ > phase3/environment/capture_utc.txt
nvidia-smi > phase3/environment/nvidia-smi.txt
nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used,driver_version,pci.bus_id,utilization.gpu --format=csv > phase3/environment/gpu_inventory.csv
python3 --version > phase3/environment/python_system.txt
./.venv/bin/python - <<'PY' > phase3/environment/python_torch.json
import json,sys,torch
print(json.dumps({'python':sys.version,'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'device_count':torch.cuda.device_count(),'devices':[{'index':i,'name':torch.cuda.get_device_name(i),'memory_free_total':torch.cuda.mem_get_info(i)} for i in range(torch.cuda.device_count())]},indent=2))
PY
free -h > phase3/environment/memory.txt
df -h . > phase3/environment/disk.txt
lscpu > phase3/environment/cpu.txt
