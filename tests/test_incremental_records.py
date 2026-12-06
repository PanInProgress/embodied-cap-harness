import tempfile
import unittest
from pathlib import Path
import numpy as np
from embodied_cap_harness.world.grid_surfaces import GridSurfaces
from embodied_cap_harness.world.world_types import Surface,Observation
from embodied_cap_harness.world.evidence_archive import EvidenceArchive

class IncrementalRecords(unittest.TestCase):
    def test_move_delete_and_snapshot(self):
        store=GridSurfaces(.01)
        first=Surface(1,(0.,0.,1.),(0.,0.,1.),1,('a',),0)
        store[1]=first;oldkey=store.keys[1];snapshot=store.copy()
        store[1]=Surface(1,(.1,0.,1.),(0.,0.,1.),1,('b',),1)
        self.assertNotIn(oldkey,store.index)
        self.assertEqual(snapshot[1],first)
        del store[1]
        self.assertFalse(store.index)
    def test_archive_flush_and_content(self):
        with tempfile.TemporaryDirectory() as folder:
            depth=np.ones((4,4));mask=np.zeros((4,4),bool)
            frame=Observation('a','c',0,0.,depth,np.eye(4),mask,mask)
            writer=EvidenceArchive(capacity=1)
            try:
                for i in range(3):writer.submit(Path(folder)/f'{i}.npz',frame)
                writer.flush()
                for i in range(3):
                    with np.load(Path(folder)/f'{i}.npz') as data:np.testing.assert_array_equal(data['depth'],depth)
            finally:writer.close()

if __name__=='__main__':unittest.main()
