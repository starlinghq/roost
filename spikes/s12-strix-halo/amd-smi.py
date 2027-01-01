#!/usr/bin/env python3
"""Read the single gfx1151 APU's shared memory counters for tools/gpu-lease."""

import re
import sys
from pathlib import Path

if sys.argv[1:] != ["--query-gpu=index,uuid,name,memory.total,memory.free", "--format=csv,noheader,nounits"]:
    sys.exit("Only the gpu-lease CSV query is supported")
drm = Path("/sys/class/drm")
dev = drm / "renderD128/device"
if list(drm.glob("renderD*")) != [dev.parent] or (dev / "vendor").read_text().strip() != "0x1002":
    sys.exit("Expected one AMD render node at renderD128")
targets = []
for node in Path("/sys/class/kfd/kfd/topology/nodes").glob("*/properties"):
    props = dict(line.split() for line in node.read_text().splitlines() if len(line.split()) == 2)
    if int(props.get("gfx_target_version", "0")):
        targets.append((int(props["gfx_target_version"]), int(props["drm_render_minor"])))
if targets != [(110501, 128)]:
    sys.exit("Expected a single gfx1151 KFD device on renderD128")
slot = re.search(r"^PCI_SLOT_NAME=([0-9a-f:.]+)$", (dev / "uevent").read_text(), re.M)
if not slot:
    sys.exit("Missing PCI address")
key = re.sub(r"[:.]", "-", slot[1])
total = int((dev / "mem_info_gtt_total").read_text())
used = int((dev / "mem_info_gtt_used").read_text())
available = (
    int(
        next(
            line.split()[1]
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
    )
    * 1024
)
if not 0 <= used <= total:
    sys.exit("Invalid GTT usage")
free = min(total - used, available)
print(f"0, GPU-AMD-{key}, AMD Strix Halo gfx1151, {total >> 20}, {free >> 20}")
