import tempfile,unittest,json
from pathlib import Path
import numpy as np
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation

class FlatMemoryTest(unittest.TestCase):
    def test_evicted_image_cannot_certify_free_space(self):
        world=WorldService(max_keyframes=1)
        mask=np.zeros((8,8),bool)
        for step in range(20):
            depth=np.full((8,8),2. if step==0 else np.nan)
            world.ingest([Observation('ob-'+str(step),'camera',step,float(step),depth,np.eye(4),mask,mask)])
        result=world.query_points([[1.,1.,1.]])
        self.assertNotEqual(result.verdict,'supported')
        self.assertEqual(result.states,(0,))
        world.close()

    def test_bounded_images_shared_blobs_and_graph(self):
        with tempfile.TemporaryDirectory() as folder:
            world=WorldService(Path(folder)/'evidence',max_keyframes=4)
            depth=np.ones((8,8));mask=np.zeros((8,8),bool)
            for step in range(40):
                world.ingest([Observation('ob-'+str(step),'camera',step,float(step),depth,
                    np.eye(4),mask,mask)])
            self.assertLessEqual(len(world._keyframes),4)
            self.assertLessEqual(len(world._raw),5)
            self.assertFalse((Path(folder)/'evidence'/'observations').exists())
            first=world.save(Path(folder)/'a');world.save(Path(folder)/'b')
            self.assertFalse((Path(folder)/'a'/'observations').exists())
            a=json.loads(first.read_text());b=json.loads((Path(folder)/'b'/'world.json').read_text())
            self.assertEqual([o.get('blob') for o in a['observations']],[o.get('blob') for o in b['observations']])
            self.assertIn('geometry_blob',a)
            loaded=WorldService.load(Path(folder)/'a')
            self.assertEqual(len(loaded.snapshot().surfaces),len(world.snapshot().surfaces))
            graph=loaded.world_graph()
            self.assertEqual(len(graph['places']),1)
            self.assertFalse(any(e['type']=='NAVIGABLE_TO' for e in graph['edges']))
            world.close();loaded.close()

if __name__=='__main__':unittest.main()
