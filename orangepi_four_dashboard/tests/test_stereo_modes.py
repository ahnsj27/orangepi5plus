"""Run the actual display/capture loop in both modes with synthetic camera frames."""
import ast
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))

class ModeLoopTests(unittest.TestCase):
    def test_rgb_and_depth_modes_both_calculate_and_display_person_distance(self):
        source=BASE/'apps/xcg11860_stereo_depth_deepx_person_v1_2.py'
        main=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main')
        events=[]
        frames=[]
        labels=[]
        class Capture:
            def read(self): events.append('capture'); return True,np.zeros((1080,3840,3),dtype=np.uint8)
            def release(self): events.append('release')
        class Detector:
            def __init__(self,**kwargs): pass
            def detect(self,frame): events.append('detect'); return [(100,100,200,300,.9)]
        class Matcher:
            def compute(self,*args): events.append('depth'); return np.full((540,960),80,dtype=np.int16)
        class Viewer:
            def __init__(self,*args,**kwargs): self.view_mode='rgb'
            def show(self,frame):
                frames.append((self.view_mode,frame.shape))
                self.view_mode='depth'
                return 27 if len(frames)==2 else 255
            def close(self): events.append('close')
        cv=SimpleNamespace(setUseOptimized=lambda _:None,setNumThreads=lambda _:None,
            useOptimized=lambda:True,getNumThreads=lambda:8,
            resize=lambda frame,*a,**k:np.zeros((540,960,3),dtype=np.uint8),
            remap=lambda frame,*a,**k:frame,cvtColor=lambda frame,*a:frame[:,:,0],
            rectangle=lambda *a:None,drawMarker=lambda *a:None,line=lambda *a:None,
            INTER_AREA=1,INTER_LINEAR=1,BORDER_CONSTANT=0,COLOR_BGR2GRAY=0,MARKER_CROSS=0)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'resource'
            path.touch()
            args=SimpleNamespace(skip=1,detect_skip=0,capture_width=3840,capture_height=1080,
                process_scale=.5,calibration=str(path),num_disparities=96,block_size=5,surface_mode=False,
                dx_config=str(path),dx_stream_config=None,dx_model=str(path),person_score=.3,max_depth_mm=10000,
                swap_eyes=False,measure_radius=4,person_depth_width=.4,person_depth_height=.55)
            ns=dict(cv2=cv,os=os,time=__import__('time'),np=np,DEFAULT_DX_ROOT=tmp,
                parse_args=lambda:args,load_calibration=lambda _:dict(baseline_mm=50,t_unit='meter'),
                prepare_rectification=lambda *a:(None,None,None,None,672),
                create_matcher=lambda *a:(Matcher(),96),DxPersonDetector=Detector,
                open_camera=lambda _:Capture(),mouse_callback=lambda *a:None,
                draw_text=lambda image,text,*a,**k:labels.append((len(frames),text)),mouse_x=-1,mouse_y=-1,
                disparity_to_color=lambda *a:np.zeros((540,960,3),dtype=np.uint8),
                median_value=lambda depth,x,y,r:float(depth[y,x]),
                analyze_center=lambda *a:dict(raw_median=5,reason='OK',depth_count=81,total=81,texture_std=5,saturated_ratio=0),
                person_box_depth=lambda depth,box,*a:(float(np.median(depth)),box,100))
            exec(compile(ast.Module(body=[main],type_ignores=[]),str(source),'exec'),ns)
            import orangepi_embed
            with patch.dict(os.environ,ORANGEPI_DASH_PARENT='1'),patch.object(orangepi_embed,'StereoView',Viewer):
                ns['main']()
        self.assertEqual(frames,[('rgb',(540,960,3)),('depth',(540,1920,3))])
        self.assertEqual(events.count('depth'),2,events)
        self.assertEqual(events.count('detect'),2)
        for frame in (0,1):
            texts=[text for index,text in labels if index==frame]
            self.assertTrue(any('Person 1' in text and 'Z: 6.72 m' in text for text in texts),texts)
            self.assertTrue(any('Center Z: 6.720 m' in text for text in texts),texts)
        self.assertIn('release',events)
        self.assertIn('close',events)
