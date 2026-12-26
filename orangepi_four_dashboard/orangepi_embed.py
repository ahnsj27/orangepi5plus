"""Native X11 embedding and reversible GUI scaling for dashboard app copies."""
import ctypes as C
import ctypes.util
import os
import signal


def enabled():
    return bool(os.environ.get('ORANGEPI_DASH_PARENT'))


def create_tk():
    import tkinter as tk
    # Tk's embedding protocol keeps both its wrapper and content windows in sync.
    root = tk.Tk(use=hex(int(os.environ['ORANGEPI_DASH_PARENT']))) if enabled() else tk.Tk()
    return root


class X11:
    def __init__(self):
        self.lib = C.CDLL(ctypes.util.find_library('X11') or 'libX11.so.6')
        self.lib.XOpenDisplay.argtypes = [C.c_char_p]
        self.lib.XOpenDisplay.restype = C.c_void_p
        self.display = self.lib.XOpenDisplay(None)
        if not self.display:
            raise RuntimeError('X11 DISPLAY를 열 수 없습니다.')
        d, w = C.c_void_p, C.c_ulong
        signatures = {
            'XReparentWindow': [d, w, w, C.c_int, C.c_int],
            'XMoveResizeWindow': [d, w, C.c_int, C.c_int, C.c_uint, C.c_uint],
            'XMapWindow': [d, w], 'XFlush': [d], 'XSync': [d, C.c_int],
            'XSetWindowBorderWidth': [d, w, C.c_uint],
            'XGetGeometry': [d, w, C.POINTER(w), C.POINTER(C.c_int), C.POINTER(C.c_int),
                             C.POINTER(C.c_uint), C.POINTER(C.c_uint),
                             C.POINTER(C.c_uint), C.POINTER(C.c_uint)],
        }
        for name, args in signatures.items():
            getattr(self.lib, name).argtypes = args
        # A parent can vanish during an orderly dashboard shutdown.
        self.error_handler = C.CFUNCTYPE(C.c_int, d, d)(lambda *_: 0)
        self.lib.XSetErrorHandler.argtypes = [C.c_void_p]
        self.lib.XSetErrorHandler(self.error_handler)

    def size(self, window):
        root, x, y = C.c_ulong(), C.c_int(), C.c_int()
        width, height, border, depth = (C.c_uint() for _ in range(4))
        ok = self.lib.XGetGeometry(self.display, window, C.byref(root), C.byref(x),
            C.byref(y), C.byref(width), C.byref(height), C.byref(border), C.byref(depth))
        return (width.value, height.value) if ok else None

    def embed(self, window, parent):
        self.lib.XReparentWindow(self.display, window, parent, 0, 0)
        self.lib.XSetWindowBorderWidth(self.display, window, 0)
        self.lib.XMapWindow(self.display, window)
        self.lib.XFlush(self.display)

    def resize(self, window, width, height):
        self.lib.XMoveResizeWindow(self.display, window, 0, 0, max(1, width), max(1, height))
        self.lib.XFlush(self.display)


class TkScaler:
    """Always rescale from stored originals; never scale previously scaled values."""
    def __init__(self, root, monitor, design):
        import tkinter.font as font
        from tkinter import ttk
        self.root, self.monitor, self.design = root, monitor, design
        self.factor, self.metrics, self.fonts, self.tree_columns = 1.0, [], [], []
        self.style = ttk.Style(root)
        self.style_metrics, self.style_fonts = [], []

        def pixels(value):
            values = value if isinstance(value, (tuple, list)) else root.tk.splitlist(str(value))
            return tuple(root.winfo_pixels(v) for v in values)

        def add_font(target, spec):
            try:
                actual = font.Font(root=root, font=spec).actual()
                obj = font.Font(root=root, **actual)
                target(obj)
                self.fonts.append((obj, int(actual['size'])))
            except Exception:
                pass

        def walk(widget):
            options = widget.keys()
            if 'font' in options and widget.cget('font'):
                add_font(lambda f, w=widget: w.configure(font=f), widget.cget('font'))
            for key in ('padding', 'padx', 'pady', 'wraplength'):
                if key in options:
                    try:
                        self.metrics.append((widget.configure, key, pixels(widget.cget(key))))
                    except Exception:
                        pass
            if widget.winfo_class() == 'Canvas':
                for key in ('width', 'height'):
                    self.metrics.append((widget.configure, key, pixels(widget.cget(key))))
            if isinstance(widget, ttk.Treeview):
                for col in ('#0',) + tuple(widget['columns']):
                    self.tree_columns.append((widget, col, widget.column(col, 'width'), widget.column(col, 'minwidth')))
            manager = widget.winfo_manager()
            if manager in ('grid', 'pack'):
                info = getattr(widget, manager + '_info')()
                for key in ('padx', 'pady', 'ipadx', 'ipady'):
                    if key in info:
                        try:
                            self.metrics.append((getattr(widget, manager + '_configure'), key, pixels(info[key])))
                        except Exception:
                            pass
            for child in widget.winfo_children():
                walk(child)
        walk(root)
        for name in ('.', 'TLabelframe.Label', 'Treeview.Heading', 'Title.TLabel', 'Value.TLabel'):
            spec = self.style.lookup(name, 'font')
            if spec:
                add_font(lambda f, n=name: self.style.configure(n, font=f), spec)
        for name, key in (('TNotebook.Tab', 'padding'), ('Treeview', 'rowheight')):
            spec = self.style.lookup(name, key)
            if spec:
                self.style_metrics.append((name, key, pixels(spec)))

        self.last_soc = None
        self.paint_original = getattr(monitor, 'paint_battery', None)
        if self.paint_original:
            def paint(soc):
                self.last_soc = soc
                self.paint_original(soc)
                canvas = monitor.battery
                canvas.scale('all', 0, 0, self.factor, self.factor)
                for item in canvas.find_all():
                    if canvas.type(item) == 'text':
                        spec = font.Font(root=root, font=canvas.itemcget(item, 'font')).actual()
                        spec['size'] = max(6, round(abs(spec['size']) * self.factor))
                        canvas.itemconfigure(item, font=tuple([spec['family'], spec['size'], spec['weight']]))
            monitor.paint_battery = paint
        # Prevent requested Treeview widths from making side columns dominate.
        if hasattr(monitor, 'tabs') and 'PackInfo' in monitor.tabs:
            for i in range(4):
                monitor.tabs['PackInfo'].columnconfigure(i, minsize=0, uniform='pack_columns')

    def apply(self, width, height):
        factor = max(.35, min(width / self.design[0], height / self.design[1]))
        if abs(factor - self.factor) < .015:
            return
        self.factor = factor
        for obj, size in self.fonts:
            obj.configure(size=(1 if size >= 0 else -1) * max(6, round(abs(size) * factor)))
        for setter, key, values in self.metrics:
            scaled = tuple(max(0, round(v * factor)) for v in values)
            try:
                setter(**{key: scaled[0] if len(scaled) == 1 else scaled})
            except Exception:
                pass
        for widget, col, width0, minimum in self.tree_columns:
            widget.column(col, minwidth=max(18, round(minimum * factor)), width=max(18, round(width0 * factor)))
        for name, key, values in self.style_metrics:
            values = tuple(max(1, round(v * factor)) for v in values)
            self.style.configure(name, **{key: values[0] if len(values) == 1 else values})
        if self.paint_original:
            self.monitor.paint_battery(self.last_soc)


def attach_tk(root, monitor=None, design=(1280, 850)):
    if not enabled():
        return
    parent = int(os.environ['ORANGEPI_DASH_PARENT'])
    root.minsize(1, 1)
    root.update_idletasks()
    x11 = X11()
    scaler = TkScaler(root, monitor, design) if monitor is not None else None
    stopped, previous = [False], [None]
    close = monitor.close if monitor is not None else root.destroy
    signal.signal(signal.SIGTERM, lambda *_: stopped.__setitem__(0, True))

    def tick():
        if stopped[0]:
            close()
            return
        size = x11.size(parent)
        if size is None:
            close()
            return
        if size != previous[0] and min(size) > 1:
            previous[0] = size
            if scaler:
                scaler.apply(*size)
        root.after(100, tick)
    root._dashboard_embedding = (x11, scaler, tick)
    tick()


def attach_qt(win):
    if not enabled():
        win.show()
        return
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtWidgets import QApplication, QSizePolicy, QLayout
    parent = int(os.environ['ORANGEPI_DASH_PARENT'])
    win.setWindowFlags(Qt.FramelessWindowHint | Qt.X11BypassWindowManagerHint)
    win.setMinimumSize(1, 1)
    win.video_label.setMinimumSize(1, 1)
    win.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
    win.db_list.setMinimumHeight(30)
    win.centralWidget().layout().setSizeConstraint(QLayout.SetNoConstraint)
    win.show()
    x11 = X11()
    window = int(win.winId())
    x11.embed(window, parent)
    baseline_font = QApplication.font()
    layouts = []

    def collect(layout):
        layouts.append((layout, layout.spacing(), layout.contentsMargins()))
        for i in range(layout.count()):
            item = layout.itemAt(i)
            child = item.layout()
            if child: collect(child)
    collect(win.centralWidget().layout())
    stop, previous = [False], [None]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))

    def tick():
        size = x11.size(parent)
        if stop[0] or size is None:
            win.close()
            return
        if size != previous[0] and min(size) > 1:
            from PyQt5.QtGui import QFont
            previous[0] = size
            factor = max(.5, min(size[0] / 1200, size[1] / 800))
            font = QFont(baseline_font)
            font.setPointSizeF(max(7.0, baseline_font.pointSizeF() * factor))
            win.setFont(font)
            for layout, spacing, margins in layouts:
                layout.setSpacing(max(2, round(max(0, spacing) * factor)))
                layout.setContentsMargins(*[round(v * factor) for v in
                    (margins.left(), margins.top(), margins.right(), margins.bottom())])
            win.resize(*size)
            x11.resize(window, *size)
    timer = QTimer(win)
    timer.timeout.connect(tick)
    timer.start(100)
    win._dashboard_embedding = (x11, timer)
    tick()


class StereoView:
    """Keep stereo inference unchanged and present frames in an embedded Tk view."""
    def __init__(self, mouse_callback, mode_controls=False):
        import tkinter as tk
        self.tk = tk
        self.root = create_tk()
        self.root.title('XCG11860 Stereo')
        self.view_mode = 'depth'
        self.mode_buttons = {}
        if mode_controls:
            toolbar = tk.Frame(self.root, bg='#17243b', height=34)
            toolbar.pack(side='top', fill='x')
            tk.Label(toolbar, text='화면 모드', bg='#17243b', fg='white',
                     font=('sans', 10)).pack(side='left', padx=8)
            for mode, title in (('rgb', 'RGB ONLY'), ('depth', 'RGB & DEPTH')):
                button = tk.Button(toolbar, text=title,
                    command=lambda m=mode: self.set_view_mode(m),
                    fg='white', activeforeground='white', activebackground='#456787',
                    font=('sans', 10), padx=12, pady=3)
                button.pack(side='left', padx=4, pady=3)
                self.mode_buttons[mode] = button
            self.set_view_mode('depth')
        self.canvas = tk.Canvas(self.root, bg='black', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.alive, self.key, self.mapping = True, 255, None
        self.stop_requested, self.photo = False, None
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.bind('<KeyPress>', self.on_key)
        def click(event):
            self.canvas.focus_set()
            if self.mapping:
                x, y, scale, width, height = self.mapping
                px, py = (event.x - x) / scale, (event.y - y) / scale
                if 0 <= px < width and 0 <= py < height:
                    mouse_callback(1, int(px), int(py), 0, None)
        self.canvas.bind('<Button-1>', click)
        attach_tk(self.root)
        # Never raise asynchronously inside ImageTk.PhotoImage.__init__.
        # Return from the display loop normally so cap.release() still runs.
        signal.signal(signal.SIGTERM, self.interrupt)

    def set_view_mode(self, mode):
        if mode not in ('rgb', 'depth'):
            raise ValueError(mode)
        self.view_mode = mode
        for name, button in self.mode_buttons.items():
            button.configure(bg='#18794e' if name == mode else '#30577f',
                             relief='sunken' if name == mode else 'raised')

    def interrupt(self, *_):
        self.stop_requested = True

    def on_key(self, event):
        self.key = {'Escape': 27, 'Tab': 9}.get(event.keysym, ord(event.char) if event.char else 255)

    def show(self, bgr):
        if self.stop_requested or not self.alive:
            self.close()
            return 27
        import cv2
        from PIL import Image, ImageTk
        self.root.update_idletasks()
        width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        ih, iw = bgr.shape[:2]
        ratio = min(width / iw, height / ih)
        dw, dh = max(1, round(iw * ratio)), max(1, round(ih * ratio))
        resized = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)), master=self.root)
        self.photo = photo
        self.canvas.delete('frame')
        ox, oy = (width - dw) // 2, (height - dh) // 2
        self.canvas.create_image(ox, oy, anchor='nw', image=photo, tags='frame')
        self.mapping = ox, oy, ratio, iw, ih
        self.root.update()
        if self.stop_requested:
            self.close()
            return 27
        key, self.key = self.key, 255
        return key

    def close(self):
        if self.alive:
            self.alive = False
            self.canvas.delete('frame')
            self.photo = None
            self.root.destroy()
