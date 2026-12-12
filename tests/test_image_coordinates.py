import unittest
from types import SimpleNamespace
import numpy as np
from embodied_cap_harness.perception.geometry_workbench import image_coordinates


class ImageCoordinateTests(unittest.TestCase):
    def test_explicit_spaces_and_bounds(self):
        frame=SimpleNamespace(depth=np.zeros((480,640)),observation_id='frame')
        result=image_coordinates(frame,[0,0,999,999],'normalized_999')
        self.assertEqual(result['box'],[0.,0.,640.,480.])
        self.assertEqual(result['source_coordinate_space'],'normalized_999')
        np.testing.assert_allclose(image_coordinates(frame,[250,250,750,750],'normalized_1000')['box'],[160,120,480,360])
        self.assertEqual(image_coordinates(frame,[10,10,100,100])['box'],[10,10,100,100])
        for box,space in [([0,0,999,999],'original_pixels'),([0,0,1000,1000],'normalized_999'),([0,0,1,1],'guess')]:
            with self.assertRaises(ValueError):image_coordinates(frame,box,space)
