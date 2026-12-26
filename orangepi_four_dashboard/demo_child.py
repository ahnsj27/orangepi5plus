"""Hardware-free native child for dashboard placement and lifecycle checks."""
import os
import sys
import time
import tkinter as tk
from orangepi_embed import attach_tk, create_tk

role = sys.argv[1]
root = create_tk()
colors = {'stereo': '#134e4a', 'face': '#1e3a8a', 'bms': '#713f12', 'sensor': '#581c87'}
root.configure(bg=colors[role])
title = tk.Label(root, text=f'{role.upper()} · DEMO\nPID {os.getpid()}',
                 font=('sans', 28), bg=colors[role], fg='white')
title.pack(expand=True)
clock = tk.Label(root, bg=colors[role], fg='white', font=('sans', 16))
clock.pack(pady=20)
started = time.monotonic()

def tick():
    clock.configure(text=f'{root.winfo_width()} × {root.winfo_height()} · {time.monotonic()-started:.1f}s')
    root.after(200, tick)

attach_tk(root)
tick()
root.mainloop()
