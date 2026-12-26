import unittest
from core import Mode, parse_modes, select_mode, pipeline_text, input_geometry

SAMPLE = """
[0]: 'MJPG' (Motion-JPEG, compressed)
    Size: Discrete 1920x1080
        Interval: Discrete 0.033s (30.000 fps)
    Size: Discrete 1280x720
        Interval: Discrete 0.017s (60.000 fps)
        Interval: Discrete 0.033s (30.000 fps)
[1]: 'YUYV' (YUYV 4:2:2)
    Size: Discrete 640x480
        Interval: Discrete 0.033s (30.000 fps)
[2]: 'NV12' (Y/CbCr 4:2:0)
    Size: Discrete 1280x720
        Interval: Discrete 0.033s (30.000 fps)
"""

class CoreTests(unittest.TestCase):
    def test_modes_keep_each_format_resolution_and_rate(self):
        modes = parse_modes(SAMPLE)
        self.assertEqual(len(modes), 5)
        self.assertIn(Mode('YUYV',640,480,30), modes)
        self.assertNotIn(Mode('YUYV',1920,1080,30), modes)

    def test_default_prefers_720p_mjpeg_30_when_available(self):
        self.assertEqual(select_mode(parse_modes(SAMPLE)), Mode('MJPG',1280,720,30))

    def test_explicit_unsupported_resolution_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'supported'):
            select_mode(parse_modes(SAMPLE), width=800, height=600)

    def test_yuyv_maps_to_gstreamer_yuy2_without_jpeg_decoder(self):
        text = pipeline_text('/dev/video0',Mode('YUYV',640,480,30))
        self.assertIn('format=YUY2',text)
        self.assertNotIn('jpegdec',text)
        self.assertIn('max-buffers=1 drop=true',text)

    def test_mjpeg_pipeline_and_fractional_rate(self):
        text = pipeline_text('/dev/v4l/by-id/camera',Mode('MJPG',1280,720,29.97))
        self.assertIn('image/jpeg',text)
        self.assertIn('jpegdec',text)
        self.assertIn('framerate=2997/100',text)

    def test_rejects_pipeline_injection_in_device(self):
        with self.assertRaises(ValueError):
            pipeline_text('/dev/video0 ! fakesink', Mode('MJPG',1280,720,30))

    def test_model_geometry_for_nhwc_and_nchw(self):
        self.assertEqual(input_geometry([1,640,640,3]), (640,640,False))
        self.assertEqual(input_geometry([1,3,384,640]), (640,384,True))
        with self.assertRaises(ValueError): input_geometry([2,640,640,3])

if __name__ == '__main__': unittest.main()
