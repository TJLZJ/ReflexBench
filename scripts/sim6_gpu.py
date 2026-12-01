"""Map the Slurm-visible CUDA device to Vulkan's renderer index by UUID."""
import os
import re
import subprocess
import sys

if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    raise RuntimeError("Require a Slurm GPU allocation or explicit CUDA_VISIBLE_DEVICES for short dev tests")

import torch

def normalize(value):
    return str(value).lower().removeprefix("gpu-").replace("-", "")

device = torch.cuda.get_device_properties(0)
uuid = normalize(device.uuid)
result = subprocess.run(["vulkaninfo", "--summary"], check=True, text=True,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
for block in re.split(r"(?m)^GPU", result.stdout)[1:]:
    ordinal = re.match(r"(\d+):", block)
    found = re.search(r"deviceUUID\s*=\s*(\S+)", block)
    if ordinal and found and normalize(found.group(1)) == uuid:
        index = int(ordinal.group(1))
        print(f"CUDA logical 0 ({device.uuid}) -> Vulkan renderer {index}", file=sys.stderr)
        print(index)
        break
else:
    raise RuntimeError(f"Allocated CUDA UUID {device.uuid} is absent from Vulkan enumeration")
