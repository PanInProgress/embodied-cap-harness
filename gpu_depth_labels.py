"""CUDA connected components for depth-continuous pixel edges."""
import sys
import numpy as np
import torch

depth = torch.as_tensor(np.load(sys.argv[1]), device="cuda", dtype=torch.float64)
height, width = depth.shape
k_noise, tau_min, depth_min, depth_max = map(float, sys.argv[3:7]) if len(sys.argv) >= 7 else (.005, .01, .05, 5.)
valid = (depth > depth_min) & (depth < depth_max)
threshold = torch.maximum(torch.full_like(depth, tau_min), 3 * k_noise * depth.square())
indices = torch.arange(height * width, device="cuda").reshape(height, width)
sources, destinations = [], []
for rows, columns in ((1, 0), (0, 1)):
    first = (slice(None, -rows or None), slice(None, -columns or None))
    second = (slice(rows, None), slice(columns, None))
    connected = valid[first] & valid[second] & (
        (depth[first] - depth[second]).abs() < torch.maximum(threshold[first], threshold[second]))
    sources.append(indices[first][connected])
    destinations.append(indices[second][connected])
source, destination = torch.cat(sources), torch.cat(destinations)
parent = indices.flatten().clone()
for iteration in range(128):
    old = parent.clone()
    left, right = parent[source], parent[destination]
    high, low = torch.maximum(left, right), torch.minimum(left, right)
    parent.scatter_reduce_(0, high, low, reduce="amin", include_self=True)
    for _ in range(24):
        jumped = parent[parent]
        if torch.equal(jumped, parent):
            break
        parent = jumped
    if torch.equal(old, parent):
        break
else:
    raise RuntimeError("CUDA component labeling failed to converge")
np.save(sys.argv[2], parent.reshape(height, width).cpu().numpy())
