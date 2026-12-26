import sys
from pathlib import Path
import unittest
import numpy as np
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))

class MirrorTests(unittest.TestCase):
    def display(self):
        try:
            from stereo_display import prepare_display
        except ImportError:
            self.fail('Display mirroring must keep image, depth and person coordinates aligned')
        return prepare_display

    def test_mirror_keeps_depth_clicks_and_boxes_on_same_person(self):
        display=self.display()
        rgb=np.arange(24).reshape(2,4,3)
        depth=np.array([[100,200,300,400],[500,600,700,800]],dtype=float)
        disparity=depth/10
        gray=depth.astype('uint8')
        color=rgb+10
        view=display(rgb,depth,disparity,gray,[(0,0,1,1,.9)],color)
        np.testing.assert_array_equal(view.rgb,rgb[:,::-1])
        np.testing.assert_array_equal(view.depth,depth[:,::-1])
        np.testing.assert_array_equal(view.disparity,disparity[:,::-1])
        np.testing.assert_array_equal(view.gray,gray[:,::-1])
        np.testing.assert_array_equal(view.color,color[:,::-1])
        self.assertEqual(view.detections,[(2,0,3,1,.9)])
        self.assertEqual(view.depth[0,3],100)
        # Drawing overlays into a display frame must not alter input/inference data.
        view.rgb[0,0]=0
        np.testing.assert_array_equal(rgb,np.arange(24).reshape(2,4,3))

    def test_unmirrored_override_retains_original_coordinates(self):
        display=self.display()
        rgb=np.arange(24).reshape(2,4,3)
        depth=np.ones((2,4))
        detections=[(0,0,1,1,.9)]
        view=display(rgb,depth,depth,depth,detections,rgb,mirror=False)
        np.testing.assert_array_equal(view.rgb,rgb)
        self.assertEqual(view.detections,detections)
