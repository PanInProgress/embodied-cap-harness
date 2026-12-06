"""Remote CUDA acceptance: compare complete partitions, not only cluster sizes."""
import os
import unittest
import numpy as np
from embodied_cap_harness.perception.segment import segment_depth_image


class GPUComponentAcceptance(unittest.TestCase):
    def test_partition_matches_cpu_with_custom_parameters(self):
        previous=os.environ.get("HARNESS_GPU_PERCEPTION")
        try:
            rng=np.random.default_rng(17)
            for _ in range(3):
                depth=rng.choice([.2,.22,.5,1.,np.nan],size=(24,31))
                parameters=dict(k_noise=.002,tau_min=.015,min_points=1,depth_range=(.1,.8))
                os.environ["HARNESS_GPU_PERCEPTION"]="0"
                cpu=segment_depth_image(depth,np.eye(4),**parameters)
                os.environ["HARNESS_GPU_PERCEPTION"]="1"
                gpu=segment_depth_image(depth,np.eye(4),**parameters)
                def canonical(clusters):
                    return sorted(tuple(sorted(tuple(point) for point in cluster.points)) for cluster in clusters)
                self.assertEqual(canonical(cpu),canonical(gpu))
        finally:
            if previous is None:os.environ.pop("HARNESS_GPU_PERCEPTION",None)
            else:os.environ["HARNESS_GPU_PERCEPTION"]=previous


if __name__=="__main__":unittest.main()
