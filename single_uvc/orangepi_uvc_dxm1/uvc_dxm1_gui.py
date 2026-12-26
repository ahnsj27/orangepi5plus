#!/usr/bin/env python3
"""OrangePi 5 Plus: native GStreamer appsink + GTK3 + DX-M1 YOLOv5s.
Requires the installed DX-APP src/python_example/common package; no SDK copies.
"""
import argparse
from datetime import datetime
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback
from core import Mode, parse_modes, select_mode, pipeline_text, input_geometry, resolve_sdk, find_yolov5_model
from ai_worker import AIWorker
from camera_discovery import discover_camera


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', type=Path, default=Path(os.environ.get('DEEPX_ROOT', '~/dx-all-suite')).expanduser(), help='DX-All Suite root')
    p.add_argument('--dx-app', type=Path, help='DX-APP root (otherwise SUITE/dx-runtime/dx_app)')
    p.add_argument('--model', type=Path, help='Standard COCO YOLOv5s .dxnn; PPU/other families unsupported')
    p.add_argument('--device', default='auto', help='auto searches XCG15357D116; or explicit /dev/videoN/by-id path')
    p.add_argument('--camera-name', default='XCG15357D116')
    p.add_argument('--camera-usb-id', default='1bcf:2ccb')
    p.add_argument('--camera-serial', help='USB serial when multiple matching cameras are attached')
    p.add_argument('--format', choices=['auto','mjpg','yuyv','nv12'], default='auto')
    p.add_argument('--width', type=int)
    p.add_argument('--height', type=int)
    p.add_argument('--fps', type=float)
    p.add_argument('--confidence', type=float, default=0.30)
    p.add_argument('--nms', type=float, default=0.45)
    p.add_argument('--preview', action='store_true', help='Start with AI off; no model required until enabled')
    p.add_argument('--fullscreen', action='store_true')
    p.add_argument('--list-modes', action='store_true', help='Print camera modes and exit')
    p.add_argument('--test-source', action='store_true', help='Use GStreamer color bars instead of camera')
    p.add_argument('--save-dir', type=Path, default=Path.home()/'Pictures'/'uvc_dxm1')
    a = p.parse_args()
    if not 0 < a.confidence <= 1 or not 0 < a.nms <= 1:
        p.error('confidence/nms must be in (0,1]')
    for key in ('width','height','fps'):
        if getattr(a,key) is not None and getattr(a,key) <= 0:
            p.error(key+' must be positive')
    return a


def camera_mode(a):
    if a.test_source:
        a.device = '/dev/video0'  # Pipeline path placeholder; videotestsrc does not open it.
        return Mode('YUYV', a.width or 1280, a.height or 720, a.fps or 30)
    if a.device == 'auto':
        node = discover_camera(a.camera_name,a.camera_usb_id,a.camera_serial)
        a.device = node.device
        print(f'Camera: {a.camera_name} -> {node.device} | USB {node.usb_id} | Product {node.product} | Serial {node.serial or "(none)"}',flush=True)
    try:
        proc = subprocess.run(['v4l2-ctl','-d',a.device,'--list-formats-ext'],
                              text=True, capture_output=True, timeout=10, check=True)
    except FileNotFoundError as e:
        raise RuntimeError('Install v4l-utils first (sudo apt install v4l-utils).') from e
    except subprocess.CalledProcessError as e:
        raise RuntimeError(e.stderr.strip() or 'Cannot query camera; check device and permissions.') from e
    modes = parse_modes(proc.stdout)
    if a.list_modes:
        print(proc.stdout)
        return None
    return select_mode(modes, None if a.format=='auto' else a.format.upper(),a.width,a.height,a.fps)


def load_libraries():
    # Import venv NumPy/OpenCV first. Do not prepend Ubuntu's dist-packages:
    # that would override working DX dependencies in the existing environment.
    global np, cv2, Gst, GstVideo, Gtk, Gdk, GLib, GdkPixbuf
    if '/usr/lib/python3/dist-packages' not in sys.path:
        sys.path.append('/usr/lib/python3/dist-packages')
    import numpy as np
    import cv2
    import gi
    gi.require_foreign('cairo')
    gi.require_version('Gst','1.0')
    gi.require_version('GstVideo','1.0')
    gi.require_version('Gtk','3.0')
    from gi.repository import Gst, GstVideo, Gtk, Gdk, GLib, GdkPixbuf
    Gst.init(None)
    cv2.setNumThreads(2)


class Detector:
    def __init__(self, a):
        suite,app = resolve_sdk(a.suite,a.dx_app)
        examples = app/'src'/'python_example'
        print(f'SDK: {suite}\nDX-APP: {app}',flush=True)
        model = a.model.expanduser() if a.model else find_yolov5_model(suite,app)
        if not model.is_file():
            raise RuntimeError(f'Model file does not exist: {model}. Correct --model path.')
        print(f'Selected model: {model}',flush=True)
        if 'ppu' in model.stem.lower():
            raise RuntimeError('PPU model unsupported. Use standard YoloV5S.dxnn.')
        sys.path.insert(0,str(examples.resolve()))
        from dx_engine import InferenceEngine
        from common.processors import LetterboxPreprocessor, YOLOv5Postprocessor
        from common.visualizers import DetectionVisualizer
        self.engine = InferenceEngine(str(model.resolve()))
        info = self.engine.get_input_tensors_info()
        if len(info) != 1:
            raise RuntimeError('Only single-input YOLOv5s models are supported.')
        self.width,self.height,self.nchw = input_geometry(info[0]['shape'])
        self.dtype = np.dtype(info[0].get('dtype',np.uint8))
        if self.dtype not in (np.dtype('uint8'),np.dtype('float32')):
            raise RuntimeError(f'Unsupported input dtype: {self.dtype}')
        self.pre = LetterboxPreprocessor(self.width,self.height)
        config = dict(obj_threshold=a.confidence,conf_threshold=a.confidence,
                      score_threshold=a.confidence,nms_threshold=a.nms,num_classes=80)
        self.post = YOLOv5Postprocessor(self.width,self.height,config)
        self.vis = DetectionVisualizer()
        self.output_logged = False
        print(f'Model: {model}\nInput: {info}',flush=True)

    def detect(self, frame):
        tensor,ctx = self.pre.process(frame)
        if self.dtype == np.dtype('float32'):
            tensor = tensor.astype(np.float32)/255.0
        if self.nchw:
            tensor = tensor.transpose(2,0,1)
        # Owned contiguous storage avoids passing a view into Gst-mapped memory to DX-RT.
        tensor = np.array(tensor,dtype=self.dtype,order='C',copy=True)
        t = time.perf_counter()
        outputs = self.engine.run([tensor])
        infer_ms = (time.perf_counter()-t)*1000
        if not self.output_logged:
            print('Output shapes:',[np.asarray(o).shape for o in outputs],flush=True)
            self.output_logged = True
        detections = self.post.process(outputs,ctx)
        return detections,infer_ms

    def render(self,frame,detections):
        return self.vis.visualize(frame,detections)


class App:
    def __init__(self,a,mode):
        self.args,self.mode = a,mode
        self.stop = threading.Event()
        self.ai_worker = AIWorker(lambda: Detector(a))
        self.ai_worker.set_enabled(not a.preview)
        self.ai = self.ai_worker.enabled
        self.lock = threading.Lock()
        self.pending,self.status,self.last = None,'Starting...',None
        self.pipeline = None
        self.full = a.fullscreen
        self.exit_code = 0
        self.window = Gtk.Window(title='OrangePi 5 Plus | UVC + DX-M1')
        self.window.set_default_size(1200,780)
        self.window.connect('delete-event',self.close)
        self.window.connect('key-press-event',self.key)
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=6)
        self.window.add(outer)
        bar = Gtk.Box(spacing=8)
        bar.set_border_width(8)
        outer.pack_start(bar,False,False,0)
        self.toggle = Gtk.ToggleButton(label='AI Detection')
        self.toggle.set_active(not a.preview)
        self.toggle.connect('toggled',self.toggle_ai)
        bar.pack_start(self.toggle,False,False,0)
        for title,callback in [('Fullscreen [F]',self.fullscreen),('Save [S]',self.save),('Quit [Q]',self.close)]:
            button = Gtk.Button(label=title)
            button.connect('clicked',callback)
            bar.pack_start(button,False,False,0)
        self.area = Gtk.DrawingArea()
        self.area.set_size_request(320,240)
        self.area.connect('draw',self.draw)
        outer.pack_start(self.area,True,True,0)
        self.pixbuf = None
        self.label = Gtk.Label(label='Starting...')
        self.label.set_xalign(0)
        self.label.set_line_wrap(True)
        self.label.set_selectable(True)
        self.label.set_margin_start(8)
        self.label.set_margin_end(8)
        self.label.set_margin_bottom(8)
        outer.pack_start(self.label,False,False,0)
        self.window.show_all()
        if self.full: self.window.fullscreen()
        GLib.timeout_add(33,self.refresh)
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, self.close)
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, self.close)
        self.worker = threading.Thread(target=self.run,name='capture-inference',daemon=True)
        self.worker.start()

    def set_status(self,text):
        with self.lock: self.status = text

    def toggle_ai(self,button):
        self.ai_worker.set_enabled(button.get_active())

    def fullscreen(self,*unused):
        self.full = not self.full
        if self.full: self.window.fullscreen()
        else: self.window.unfullscreen()

    def key(self,window,event):
        key = Gdk.keyval_name(event.keyval).lower()
        if key in ('q','escape'): self.close()
        elif key == 'f': self.fullscreen()
        elif key == 's': self.save()
        elif key == 'a': self.toggle.set_active(not self.toggle.get_active())

    def save(self,*unused):
        if self.last is None: return
        try:
            self.args.save_dir.mkdir(parents=True,exist_ok=True)
            path = self.args.save_dir/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.jpg')
            if not cv2.imwrite(str(path),self.last): raise OSError('JPEG write failed')
            self.label.set_text('Saved: '+str(path))
            print('Saved:',path,flush=True)
        except Exception as e: self.label.set_text('Save failed: '+str(e))

    def draw(self,area,cr):
        cr.set_source_rgb(0.035,0.045,0.06)
        cr.paint()
        if self.pixbuf is None: return
        w,h = area.get_allocated_width(),area.get_allocated_height()
        pw,ph = self.pixbuf.get_width(),self.pixbuf.get_height()
        scale = min(w/pw,h/ph)
        cr.save()
        cr.translate((w-pw*scale)/2,(h-ph*scale)/2)
        cr.scale(scale,scale)
        Gdk.cairo_set_source_pixbuf(cr,self.pixbuf,0,0)
        cr.paint()
        cr.restore()

    def refresh(self):
        if self.stop.is_set(): return False
        with self.lock:
            item,self.pending = self.pending,None
            status = self.status
        if self.toggle.get_active() and not self.ai.is_set():
            self.toggle.handler_block_by_func(self.toggle_ai)
            self.toggle.set_active(False)
            self.toggle.handler_unblock_by_func(self.toggle_ai)
        self.label.set_text(status)
        if item is not None:
            self.last = item
            rgb = cv2.cvtColor(item,cv2.COLOR_BGR2RGB)
            h,w = rgb.shape[:2]
            self.pixbuf = GdkPixbuf.Pixbuf.new_from_bytes(GLib.Bytes.new(rgb.tobytes()),
                              GdkPixbuf.Colorspace.RGB,False,8,w,h,w*3)
            self.area.queue_draw()
        return True

    def close(self,*unused):
        if not self.stop.is_set():
            self.stop.set()
            Gtk.main_quit()
        return False

    def run(self):
        pipe = None
        try:
            text = pipeline_text(self.args.device,self.mode,self.args.test_source)
            print('Pipeline:',text,flush=True)
            pipe = Gst.parse_launch(text)
            self.pipeline = pipe
            sink = pipe.get_by_name('frames')
            bus = pipe.get_bus()
            if pipe.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                raise RuntimeError('GStreamer could not enter PLAYING state.')
            last_frame,last_output = time.monotonic(),time.perf_counter()
            while not self.stop.is_set():
                message = bus.timed_pop_filtered(0,Gst.MessageType.ERROR|Gst.MessageType.EOS)
                if message:
                    if message.type == Gst.MessageType.ERROR:
                        error,debug = message.parse_error()
                        raise RuntimeError(f'{error.message}\n{debug or ""}')
                    raise RuntimeError('Camera stream ended (EOS).')
                sample = sink.emit('try-pull-sample',100*Gst.MSECOND)
                if sample is None:
                    if time.monotonic()-last_frame > 8:
                        raise RuntimeError('No camera frame for 8 seconds. Check supported modes, camera ownership and USB connection.')
                    continue
                last_frame = time.monotonic()
                info = GstVideo.VideoInfo.new_from_caps(sample.get_caps())
                buf = sample.get_buffer()
                ok,mapped = buf.map(Gst.MapFlags.READ)
                if not ok: raise RuntimeError('Cannot map GStreamer frame.')
                try:
                    frame = np.ndarray((info.height,info.width,3),dtype=np.uint8,
                          buffer=mapped.data,offset=info.offset[0],strides=(info.stride[0],3,1)).copy()
                finally: buf.unmap(mapped)
                # Capture remains active while the separate worker loads or runs AI.
                self.ai_worker.submit(frame)
                result = self.ai_worker.snapshot()
                count = 0
                if result['state'] == 'ready' and time.monotonic()-result['timestamp'] < 1.0:
                    count = len(result['detections'])
                    try:
                        frame = result['render'](frame,result['detections'])
                    except Exception as exc:
                        self.ai_worker.set_enabled(False)
                        result = dict(result,state='error',error='Drawing failed: '+str(exc))
                elapsed = max(time.perf_counter()-last_output,1e-6)
                last_output = time.perf_counter()
                status = (f'{self.args.device} | {self.mode} | View {1/elapsed:.1f} FPS | '
                          f'AI {result["state"].upper()} | Objects {count} | '
                          f'AI {result["fps"]:.1f} FPS | Inference {result["infer_ms"]:.1f} ms')
                if result['error']: status += ' | '+result['error']
                with self.lock: self.pending,self.status = frame,status
        except Exception as e:
            traceback.print_exc()
            self.exit_code = 1
            self.set_status('ERROR: '+str(e)+' | See terminal. Close window to exit.')
        finally:
            if pipe is not None: pipe.set_state(Gst.State.NULL)
            self.pipeline = None


def main():
    a = arguments()
    mode = camera_mode(a)
    if mode is None: return 0
    print('Selected camera mode:',mode,flush=True)
    load_libraries()
    ok,_ = Gtk.init_check(None)
    if not ok: raise RuntimeError('No graphical display. Run from the OrangePi desktop or a working remote desktop.')
    app = App(a,mode)
    Gtk.main()
    app.worker.join(timeout=2)
    app.ai_worker.close()
    return app.exit_code

if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        print(f'ERROR: {exc}',file=sys.stderr)
        sys.exit(1)
