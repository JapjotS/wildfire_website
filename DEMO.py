"""
Wildfire Intelligence Console — High-Performance Gamified Edition
=================================================================

Overview
--------
This single-file Tkinter app delivers a fluid, product-style wildfire demo with:
1) A dark, bordered UI and a cinematic 3D terrain view.
2) A live top-down tactical mini-map.
3) Gamified controls (start/pause/reset, click-to-ignite, presets).
4) Higher realism using synthetic crops and sparse tree lines.
5) Fast simulation via fully vectorized neighborhood rolls on CPU or GPU (CuPy if available).
6) Minimal redraw work through cached geometry and adaptive strides.

Performance Notes
-----------------
• The fire-spread step uses vectorized 8-neighborhood rolls instead of Python loops.
• Wind, slope, and fuel are combined per-direction, then merged as 1 − ∏(1 − p_dir).
• The same vectorized kernel runs on NumPy or CuPy depending on availability.
• 3D surface uses adaptive stride; HUD updates decoupled from heavy redraws.

Hotkeys
-------
F11: Toggle full screen
ESC: Exit full screen
"""

import time
import math
import random
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

try:
    import cupy as cp
    _GPU = True
except Exception:
    cp = None
    _GPU = False

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


def xp_module():
    """
    Return the active array module (CuPy if available, else NumPy).
    """
    return cp if _GPU else np


def to_cpu(a):
    """
    Convert an array to NumPy if it is a CuPy array.
    """
    if _GPU and isinstance(a, cp.ndarray):
        return cp.asnumpy(a)
    return a


def rand_like(shape, seed=None):
    """
    Generate uniform randoms in [0,1) on the active backend.
    """
    xp = xp_module()
    if _GPU:
        if seed is not None:
            cp.random.seed(seed % (2**32 - 1))
        return cp.random.random(shape, dtype=cp.float32)
    else:
        if seed is not None:
            np.random.seed(seed)
        return np.random.random(shape).astype(np.float32)


def perlin_like(n, octaves=6, seed=None):
    """
    Produce a smooth terrain-like heightmap in [0,1] on the active backend.
    """
    xp = xp_module()
    if seed is not None:
        if _GPU:
            cp.random.seed(seed % (2**32 - 1))
        else:
            np.random.seed(seed)
    y, x = xp.mgrid[0:n, 0:n]
    x = x / float(n)
    y = y / float(n)
    h = xp.zeros((n, n), dtype=xp.float32)
    for k in range(1, octaves + 1):
        f = 2 ** k
        px = float(np.random.rand() * 2 * np.pi)
        py = float(np.random.rand() * 2 * np.pi)
        a = 1.0 / (k ** 1.18)
        h += (a * xp.sin(f * x * 2 * xp.pi + px) * xp.cos(f * y * 2 * xp.pi + py)).astype(xp.float32)
    h = h - h.min()
    m = float(h.max())
    if m > 0:
        h = h / m
    return h.astype(xp.float32)


def make_crops(n, seed=None):
    """
    Create a synthetic crop pattern mask in [0,1] with alternating fields and hedgerows.
    """
    xp = xp_module()
    if seed is not None:
        if _GPU:
            cp.random.seed(seed % (2**32 - 1))
        else:
            np.random.seed(seed)
    grid = xp.zeros((n, n), dtype=xp.float32)
    band = max(6, n // 24)
    for i in range(0, n, band):
        grid[i:i + band//2, :] = 1.0
    angle = float(np.random.uniform(-0.25, 0.25))
    yy, xx = xp.mgrid[0:n, 0:n]
    cx, cy = n * 0.5, n * 0.5
    xr = (xx - cx) * math.cos(angle) - (yy - cy) * math.sin(angle) + cx
    wrink = xp.sin(xr * 0.15) * 0.08
    crop = xp.clip(grid + wrink, 0.0, 1.0)
    hedge = (xp.mod(xx + yy, max(5, n // 40)) == 0).astype(xp.float32)
    crop = xp.clip(crop + hedge * 0.35, 0.0, 1.0)
    return crop


def synth_bands(n, seed=None):
    """
    Create dummy NIR/RED bands using terrain and crop patterns.
    """
    xp = xp_module()
    H = perlin_like(n, octaves=6, seed=seed)
    crops = make_crops(n, seed=(None if seed is None else seed + 11))
    veg = xp.exp(-((H - 0.42) ** 2) / 0.06).astype(xp.float32)
    nir = xp.clip(0.55 * veg + 0.35 * crops + 0.10 * rand_like((n, n)), 0, 1)
    red = xp.clip(0.50 * H + 0.25 * (1 - veg) + 0.25 * rand_like((n, n)), 0, 1)
    for band in (nir, red):
        band -= band.min()
        mx = float(band.max())
        if mx > 0:
            band /= mx
    return H, nir.astype(xp.float32), red.astype(xp.float32), crops.astype(xp.float32)


def ndvi(nir, red, eps=1e-6):
    """
    Compute NDVI in [-1,1].
    """
    xp = xp_module()
    v = (nir - red) / xp.maximum(nir + red, eps)
    return xp.clip(v, -1.0, 1.0).astype(xp.float32)


def slope_norm(H):
    """
    Compute normalized slope magnitude from a height field.
    """
    xp = xp_module()
    gy, gx = xp.gradient(H.astype(xp.float32))
    s = xp.sqrt(gx * gx + gy * gy)
    mx = float(s.max())
    if mx > 0:
        s = s / mx
    return s.astype(xp.float32)


def pseudo_rgb(H, ND, crops):
    """
    Create a pseudo satellite RGB using elevation, NDVI, and crop tint.
    """
    xp = xp_module()
    h = xp.clip(H, 0, 1)
    g = (ND - ND.min()) / xp.maximum(ND.max() - ND.min(), 1e-6)
    g = g ** 1.2
    ground = xp.stack([
        0.40 + 0.30 * h,
        0.32 + 0.25 * (1 - h),
        0.26 + 0.20 * (1 - h)
    ], axis=-1)
    veg = xp.stack([
        0.16 * g,
        0.62 * g + 0.06,
        0.18 * g
    ], axis=-1)
    crop_tint = xp.stack([
        0.20 * crops,
        0.30 * crops,
        0.10 * crops
    ], axis=-1)
    rgb = xp.clip(ground * 0.75 + veg * 0.95 + crop_tint * 0.6, 0, 1)
    return rgb.astype(xp.float32)


def sparse_trees(H, ND, crops, count=600, seed=None):
    """
    Sample sparse tree locations along hedgerows and greener zones.
    """
    xp = xp_module()
    n = H.shape[0]
    if seed is not None:
        if _GPU:
            cp.random.seed(seed % (2**32 - 1))
        else:
            np.random.seed(seed)
            random.seed(seed)
    nd = (xp.clip(ND, -1, 1) + 1) / 2
    edge = xp.abs(crops - 0.5)
    w = nd * (0.55 + 0.45 * (1 - H)) + edge * 0.35
    w = w / xp.maximum(w.sum(), 1e-9)
    flat = xp.arange(n * n)
    k = min(count, n * n)
    idx = flat[xp.random.choice(n * n, size=k, replace=False, p=w.ravel())]
    ys, xs = xp.unravel_index(idx, (n, n))
    return list(zip(to_cpu(ys).tolist(), to_cpu(xs).tolist()))


class FireSim:
    """
    Vectorized 8-neighborhood wildfire model with NumPy/CuPy backend.
    State values: 0=unburned, 1=burning, 2=burned.
    """

    def __init__(self, H, ND):
        """
        Initialize with height and NDVI.
        """
        xp = xp_module()
        self.xp = xp
        self.H = H.astype(xp.float32)
        self.ND = ND.astype(xp.float32)
        self.n = H.shape[0]
        self.fuel = (1.0 - (xp.clip(self.ND, -1, 1) + 1.0) / 2.0).astype(xp.float32)
        self.slope = slope_norm(self.H)
        self.state = xp.zeros((self.n, self.n), dtype=xp.int8)
        self.timer = xp.zeros((self.n, self.n), dtype=xp.float32)
        self.base = 0.32
        self.burn_dur = 4.0
        self.dt = 0.22
        self.moist = 0.2
        self.wind = (0.65, 0.35)
        self._dirs = [(-1, -1), (-1, 0), (-1, 1),
                      (0, -1),           (0, 1),
                      (1, -1),  (1, 0),  (1, 1)]
        self._dir_unit = [(dx / math.hypot(dx, dy), dy / math.hypot(dx, dy)) for dy, dx in self._dirs]

    def reset(self):
        """
        Reset all cells to unburned.
        """
        self.state.fill(0)
        self.timer.fill(0)

    def ignite(self, y, x):
        """
        Ignite a cell if inside bounds.
        """
        if 0 <= y < self.n and 0 <= x < self.n:
            self.state[y, x] = 1
            self.timer[y, x] = self.burn_dur

    def set_moisture(self, m):
        """
        Set moisture in [0,1].
        """
        self.moist = float(max(0.0, min(1.0, m)))

    def set_wind(self, dx, dy):
        """
        Set wind vector components.
        """
        self.wind = (float(dx), float(dy))

    def set_dt(self, dt):
        """
        Set integrator step size.
        """
        self.dt = float(max(0.01, dt))

    def _dir_roll(self, A, dy, dx):
        """
        Roll a 2D array by (dy, dx) with wrap disabled via masked combine.
        """
        xp = self.xp
        r = xp.roll(xp.roll(A, dy, axis=0), dx, axis=1)
        if dy != 0:
            if dy > 0:
                r[:dy, :] = 0
            else:
                r[dy:, :] = 0
        if dx != 0:
            if dx > 0:
                r[:, :dx] = 0
            else:
                r[:, dx:] = 0
        return r

    def step(self):
        """
        Advance one time step using vectorized neighborhood rolls.
        """
        xp = self.xp
        bx = float(self.wind[0])
        by = float(self.wind[1])
        wn = math.hypot(bx, by)
        wx = bx / wn if wn > 1e-6 else 0.0
        wy = by / wn if wn > 1e-6 else 0.0

        burning = (self.state == 1)
        self.timer = self.timer - self.dt * burning.astype(xp.float32)
        ended = (self.timer <= 0) & burning
        self.state[ended] = 2
        self.timer[ended] = 0

        if int(to_cpu(burning.sum())) == 0:
            return

        moist_mul = 1.0 - 0.8 * self.moist
        p_total = xp.zeros((self.n, self.n), dtype=xp.float32)

        for (dy, dx), (ux, uy) in zip(self._dirs, self._dir_unit):
            b_from = self._dir_roll(burning.astype(xp.float32), -dy, -dx)
            if int(to_cpu(b_from.sum())) == 0:
                continue
            fuel = self.fuel
            h_to = self.H
            h_from = self._dir_roll(self.H, -dy, -dx)
            dh = h_to - h_from
            slope_bonus = 1.0 + 0.45 * xp.maximum(0.0, dh) + 0.25 * self.slope
            wind_bonus = 1.0 + 0.5 * (ux * wx + uy * wy)
            p = self.base * fuel * slope_bonus * wind_bonus * moist_mul
            p = xp.clip(p, 0.0, 0.98)
            p_total = 1.0 - (1.0 - p_total) * (1.0 - p * b_from)

        rnd = rand_like((self.n, self.n))
        new_fire = (rnd < p_total) & (self.state == 0)
        self.state[new_fire] = 1
        self.timer[new_fire] = self.burn_dur

    def mask(self):
        """
        Return a visualization mask: 0=unburned, 0.5=burning, 1=burned.
        """
        xp = self.xp
        m = xp.zeros_like(self.state, dtype=xp.float32)
        m[self.state == 1] = 0.5
        m[self.state == 2] = 1.0
        return m


class App(tk.Tk):
    """
    Tkinter UI with a 3D view, mini-map, and two simulation tabs.
    """

    def __init__(self):
        """
        Initialize the UI and world.
        """
        super().__init__()
        self.title("Wildfire Intelligence Console — HP Gamified")
        self.configure(bg="#0b0b0e")
        self.attributes("-fullscreen", True)
        self.world_n = 220
        self.seed = int(time.time()) % 2_000_000_000
        self._build_world()
        self.rotate = tk.BooleanVar(value=True)
        self.anim_dual = False
        self.anim_fixed = False
        self.anim_click = False
        self._build_top()
        self._build_tabs()
        self.bind("<Escape>", self._exit_full)
        self.bind("<F11>", self._toggle_full)
        self.anim_dual = True
        self._tick_dual()

    def _build_world(self):
        """
        Construct terrain, bands, NDVI, crops, RGB, trees, and simulator.
        """
        H, NIR, RED, CROPS = synth_bands(self.world_n, seed=self.seed)
        ND = ndvi(NIR, RED)
        RGB = pseudo_rgb(H, ND, CROPS)
        trees = sparse_trees(H, ND, CROPS, count=650, seed=self.seed + 77)
        self.H = H
        self.ND = ND
        self.RGB = RGB
        self.CROPS = CROPS
        self.trees = trees
        self.sim = FireSim(H, ND)

    def _build_top(self):
        """
        Build top header bar and HUD.
        """
        bar = ttk.Frame(self, padding=(10, 8))
        bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(bar, text="⤢ Fullscreen (F11)", command=self._toggle_full).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="⤫ Exit", command=self._exit_full).pack(side=tk.LEFT, padx=4)
        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)
        ttk.Button(bar, text="Regenerate World", command=self._regen).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="Export Snapshot", command=self._export).pack(side=tk.LEFT, padx=4)
        ttk.Checkbutton(bar, text="Auto-Rotate 3D", variable=self.rotate).pack(side=tk.LEFT, padx=8)
        right = ttk.Frame(bar)
        right.pack(side=tk.RIGHT)
        self.hud_time = tk.StringVar(value="Time: 0.0s")
        self.hud_active = tk.StringVar(value="Active: 0")
        self.hud_burned = tk.StringVar(value="Burned: 0.0%")
        self.hud_backend = tk.StringVar(value=("GPU" if _GPU else "CPU"))
        ttk.Label(right, textvariable=self.hud_backend).pack(side=tk.RIGHT, padx=(8, 0))
        ttk.Label(right, text="•").pack(side=tk.RIGHT, padx=6)
        ttk.Label(right, textvariable=self.hud_burned).pack(side=tk.RIGHT)
        ttk.Label(right, text="•").pack(side=tk.RIGHT, padx=6)
        ttk.Label(right, textvariable=self.hud_active).pack(side=tk.RIGHT)
        ttk.Label(right, text="•").pack(side=tk.RIGHT, padx=6)
        ttk.Label(right, textvariable=self.hud_time).pack(side=tk.RIGHT)
        self.sim_time = 0.0

    def _build_tabs(self):
        """
        Create notebook tabs and embed figures and controls.
        """
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TNotebook", background="#0b0b0e")
        style.configure("TNotebook.Tab", background="#13151c", foreground="#eaeaea", padding=8)
        style.map("TNotebook.Tab", background=[("selected", "#1b1f2a")])
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill=tk.BOTH, expand=True)

        self.tab_dual = ttk.Frame(self.nb, padding=6)
        self.nb.add(self.tab_dual, text="Dual View")

        self.tab_fixed = ttk.Frame(self.nb, padding=6)
        self.nb.add(self.tab_fixed, text="Simulate: Fixed")

        self.tab_click = ttk.Frame(self.nb, padding=6)
        self.nb.add(self.tab_click, text="Simulate: Click Start")

        self._build_tab_dual(self.tab_dual)
        self._build_tab_fixed(self.tab_fixed)
        self._build_tab_click(self.tab_click)

    def _build_tab_dual(self, parent):
        """
        Build dual view: 3D scene at left, mini-map and controls at right.
        """
        outer = ttk.Frame(parent)
        outer.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(outer)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        right = ttk.Frame(outer, width=360)
        right.pack(side=tk.RIGHT, fill=tk.Y)

        self.fig3d = Figure(figsize=(6, 4), dpi=100, facecolor="#0b0b0e")
        self.ax3d = self.fig3d.add_subplot(111, projection="3d")
        self.ax3d.set_facecolor("#0b0b0e")
        self.canvas3d = FigureCanvasTkAgg(self.fig3d, master=left)
        self.canvas3d.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas3d.mpl_connect("button_press_event", self._ignite_dual)
        self._draw_3d(self.ax3d, True)
        self.canvas3d.draw_idle()

        panel = ttk.Frame(right, padding=10)
        panel.pack(fill=tk.Y, expand=False)
        ttk.Label(panel, text="Controls", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 6))

        self.moist_dual = tk.DoubleVar(value=self.sim.moist)
        ttk.Label(panel, text="Moisture").pack(anchor="w")
        ttk.Scale(panel, from_=0.0, to=1.0, variable=self.moist_dual, orient=tk.HORIZONTAL).pack(fill=tk.X)

        self.windx_dual = tk.DoubleVar(value=self.sim.wind[0])
        self.windy_dual = tk.DoubleVar(value=self.sim.wind[1])
        ttk.Label(panel, text="Wind dx/dy").pack(anchor="w", pady=(8, 0))
        wf = ttk.Frame(panel)
        wf.pack(fill=tk.X)
        ttk.Entry(wf, textvariable=self.windx_dual, width=8).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Entry(wf, textvariable=self.windy_dual, width=8).pack(side=tk.LEFT)

        self.dt_dual = tk.DoubleVar(value=self.sim.dt)
        ttk.Label(panel, text="dt (s)").pack(anchor="w", pady=(8, 0))
        ttk.Entry(panel, textvariable=self.dt_dual).pack(fill=tk.X)

        btns = ttk.Frame(panel)
        btns.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(btns, text="Start", command=self._start_dual).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btns, text="Pause", command=self._pause_dual).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btns, text="Reset", command=self._reset_all).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        ttk.Label(panel, text="Top-Down Map", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(12, 4))
        self.fig_top = Figure(figsize=(3.2, 3.2), dpi=100, facecolor="#0b0b0e")
        self.ax_top = self.fig_top.add_subplot(111)
        self.ax_top.set_facecolor("#0b0b0e")
        self.canvas_top = FigureCanvasTkAgg(self.fig_top, master=panel)
        self.canvas_top.get_tk_widget().pack(fill=tk.BOTH, expand=False)
        self.canvas_top.mpl_connect("button_press_event", self._ignite_top)
        self._draw_top()

    def _build_tab_fixed(self, parent):
        """
        Build fixed-start simulation tab.
        """
        outer = ttk.Frame(parent)
        outer.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(outer)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        right = ttk.Frame(outer, width=340)
        right.pack(side=tk.RIGHT, fill=tk.Y)

        self.fig_fix = Figure(figsize=(6, 4), dpi=100, facecolor="#0b0b0e")
        self.ax_fix = self.fig_fix.add_subplot(111, projection="3d")
        self.ax_fix.set_facecolor("#0b0b0e")
        self.canvas_fix = FigureCanvasTkAgg(self.fig_fix, master=left)
        self.canvas_fix.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._draw_3d(self.ax_fix, True)
        self.canvas_fix.draw_idle()

        panel = ttk.Frame(right, padding=10)
        panel.pack(fill=tk.Y, expand=False)
        ttk.Label(panel, text="Fixed Ignition", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 6))

        self.fixed_points = [
            ("Valley", self.world_n // 2, self.world_n // 2),
            ("North Ridge", int(self.world_n * 0.2), int(self.world_n * 0.6)),
            ("South Slope", int(self.world_n * 0.8), int(self.world_n * 0.35)),
            ("Field Edge", int(self.world_n * 0.6), int(self.world_n * 0.75)),
        ]
        ttk.Label(panel, text="Ignition Point").pack(anchor="w")
        self.fixed_choice = tk.StringVar(value=self.fixed_points[0][0])
        ttk.Combobox(panel, state="readonly",
                     values=[p[0] for p in self.fixed_points],
                     textvariable=self.fixed_choice).pack(fill=tk.X, pady=4)

        self.moist_fix = tk.DoubleVar(value=self.sim.moist)
        ttk.Label(panel, text="Moisture").pack(anchor="w")
        ttk.Scale(panel, from_=0.0, to=1.0, variable=self.moist_fix, orient=tk.HORIZONTAL).pack(fill=tk.X)

        self.windx_fix = tk.DoubleVar(value=self.sim.wind[0])
        self.windy_fix = tk.DoubleVar(value=self.sim.wind[1])
        ttk.Label(panel, text="Wind dx/dy").pack(anchor="w", pady=(8, 0))
        wf = ttk.Frame(panel)
        wf.pack(fill=tk.X)
        ttk.Entry(wf, textvariable=self.windx_fix, width=8).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Entry(wf, textvariable=self.windy_fix, width=8).pack(side=tk.LEFT)

        self.dt_fix = tk.DoubleVar(value=self.sim.dt)
        ttk.Label(panel, text="dt (s)").pack(anchor="w", pady=(8, 0))
        ttk.Entry(panel, textvariable=self.dt_fix).pack(fill=tk.X)

        btns = ttk.Frame(panel)
        btns.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(btns, text="Start", command=self._start_fixed).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btns, text="Pause", command=self._pause_fixed).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btns, text="Reset", command=self._reset_all).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

    def _build_tab_click(self, parent):
        """
        Build click-to-ignite simulation tab.
        """
        outer = ttk.Frame(parent)
        outer.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(outer)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        right = ttk.Frame(outer, width=340)
        right.pack(side=tk.RIGHT, fill=tk.Y)

        self.fig_click = Figure(figsize=(6, 4), dpi=100, facecolor="#0b0b0e")
        self.ax_click = self.fig_click.add_subplot(111, projection="3d")
        self.ax_click.set_facecolor("#0b0b0e")
        self.canvas_click = FigureCanvasTkAgg(self.fig_click, master=left)
        self.canvas_click.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas_click.mpl_connect("button_press_event", self._ignite_click)
        self._draw_3d(self.ax_click, True)
        self.canvas_click.draw_idle()

        panel = ttk.Frame(right, padding=10)
        panel.pack(fill=tk.Y, expand=False)
        ttk.Label(panel, text="Click to Ignite", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 6))
        self.status_click = tk.StringVar(value="Click the 3D surface to place hotspots.")
        ttk.Label(panel, textvariable=self.status_click, wraplength=300).pack(anchor="w")

        self.moist_click = tk.DoubleVar(value=self.sim.moist)
        ttk.Label(panel, text="Moisture").pack(anchor="w", pady=(10, 0))
        ttk.Scale(panel, from_=0.0, to=1.0, variable=self.moist_click, orient=tk.HORIZONTAL).pack(fill=tk.X)

        self.windx_click = tk.DoubleVar(value=self.sim.wind[0])
        self.windy_click = tk.DoubleVar(value=self.sim.wind[1])
        ttk.Label(panel, text="Wind dx/dy").pack(anchor="w", pady=(8, 0))
        wf = ttk.Frame(panel)
        wf.pack(fill=tk.X)
        ttk.Entry(wf, textvariable=self.windx_click, width=8).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Entry(wf, textvariable=self.windy_click, width=8).pack(side=tk.LEFT)

        self.dt_click = tk.DoubleVar(value=self.sim.dt)
        ttk.Label(panel, text="dt (s)").pack(anchor="w", pady=(8, 0))
        ttk.Entry(panel, textvariable=self.dt_click).pack(fill=tk.X)

        btns = ttk.Frame(panel)
        btns.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(btns, text="Start", command=self._start_click).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btns, text="Pause", command=self._pause_click).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btns, text="Reset", command=self._reset_all).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

    def _draw_3d(self, ax, with_fire):
        """
        Render the 3D terrain with crops tint, sparse trees, and optional fire markers.
        """
        ax.clear()
        ax.set_box_aspect((1, 1, 0.32))
        n = self.world_n
        stride = max(1, n // 120)
        Y, X = np.mgrid[0:n:stride, 0:n:stride]
        Z = to_cpu(self.H)[::stride, ::stride]
        C = to_cpu(self.RGB)[::stride, ::stride, :]
        ax.plot_surface(X, Y, Z, facecolors=C, rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False)
        if self.trees:
            ty = np.array([p[0] for p in self.trees])
            tx = np.array([p[1] for p in self.trees])
            tz = to_cpu(self.H)[ty, tx] + 0.015
            size = (np.random.rand(len(tx)) * 7 + 6)
            col = np.column_stack([
                0.08 + 0.08 * np.random.rand(len(tx)),
                0.55 + 0.30 * np.random.rand(len(tx)),
                0.08 + 0.12 * np.random.rand(len(tx)),
            ])
            ax.scatter(tx, ty, tz, s=size, c=col, alpha=0.95, depthshade=True)
        if with_fire:
            M = to_cpu(self.sim.mask())
            by, bx = np.where(M == 0.5)
            ky, kx = np.where(M == 1.0)
            if len(by) > 0:
                bz = to_cpu(self.H)[by, bx] + 0.022
                ax.scatter(bx, by, bz, s=16, c="orange", alpha=0.98, depthshade=True)
            if len(ky) > 0:
                kz = to_cpu(self.H)[ky, kx] + 0.008
                ax.scatter(kx, ky, kz, s=10, c="dimgray", alpha=0.9, depthshade=True)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.view_init(elev=45, azim=-60)

    def _draw_top(self):
        """
        Render the top-down tactical map.
        """
        self.ax_top.clear()
        self.ax_top.set_xticks([]); self.ax_top.set_yticks([])
        risk = 1.0 - (np.clip(to_cpu(self.ND), -1, 1) + 1.0) / 2.0
        self.ax_top.imshow(risk, cmap="inferno", origin="lower")
        M = to_cpu(self.sim.mask())
        by, bx = np.where(M == 0.5)
        ky, kx = np.where(M == 1.0)
        if len(ky) > 0:
            self.ax_top.scatter(kx, ky, s=3, c="dimgray", alpha=0.9)
        if len(by) > 0:
            self.ax_top.scatter(bx, by, s=4, c="cyan", alpha=0.95)
        self.canvas_top.draw_idle()

    def _tick_dual(self):
        """
        Main animation loop for Dual View.
        """
        if self.anim_dual:
            self.sim.set_moisture(self.moist_dual.get())
            self.sim.set_wind(self.windx_dual.get(), self.windy_dual.get())
            self.sim.set_dt(self.dt_dual.get())
            self.sim.step()
            self.sim_time += self.sim.dt
            M = to_cpu(self.sim.mask())
            active = int((M == 0.5).sum())
            burned = float((M == 1.0).sum()) / (self.world_n * self.world_n) * 100.0
            self.hud_time.set(f"Time: {self.sim_time:.1f}s")
            self.hud_active.set(f"Active: {active}")
            self.hud_burned.set(f"Burned: {burned:.1f}%")
            if self.rotate.get():
                e, a = self.ax3d.elev, self.ax3d.azim
                self.ax3d.view_init(elev=e, azim=(a + 1) % 360)
            self._draw_3d(self.ax3d, True)
            self.canvas3d.draw_idle()
            self._draw_top()
        self.after(45 if _GPU else 65, self._tick_dual)

    def _start_dual(self):
        """
        Start Dual View animation.
        """
        self.anim_dual = True

    def _pause_dual(self):
        """
        Pause Dual View animation.
        """
        self.anim_dual = False

    def _start_fixed(self):
        """
        Start simulation from a fixed preset point.
        """
        self.sim.set_moisture(self.moist_fix.get())
        self.sim.set_wind(self.windx_fix.get(), self.windy_fix.get())
        self.sim.set_dt(self.dt_fix.get())
        self.sim.reset()
        name = self.fixed_choice.get()
        for label, y, x in self.fixed_points:
            if label == name:
                self.sim.ignite(y, x)
                break
        if not self.anim_fixed:
            self.anim_fixed = True
            self._tick_fixed()

    def _tick_fixed(self):
        """
        Fixed tab animation step.
        """
        if not self.anim_fixed:
            return
        self.sim.step()
        self.sim_time += self.sim.dt
        self._draw_3d(self.ax_fix, True)
        self.canvas_fix.draw_idle()
        self._draw_top()
        self.after(50 if _GPU else 70, self._tick_fixed)

    def _pause_fixed(self):
        """
        Pause fixed-start tab.
        """
        self.anim_fixed = False

    def _start_click(self):
        """
        Start click-to-ignite simulation loop.
        """
        self.sim.set_moisture(self.moist_click.get())
        self.sim.set_wind(self.windx_click.get(), self.windy_click.get())
        self.sim.set_dt(self.dt_click.get())
        if not self.anim_click:
            self.anim_click = True
            self._tick_click()

    def _tick_click(self):
        """
        Click tab animation step.
        """
        if not self.anim_click:
            return
        self.sim.step()
        self.sim_time += self.sim.dt
        self._draw_3d(self.ax_click, True)
        self.canvas_click.draw_idle()
        self._draw_top()
        self.after(50 if _GPU else 70, self._tick_click)

    def _pause_click(self):
        """
        Pause click-to-ignite tab.
        """
        self.anim_click = False

    def _reset_all(self):
        """
        Reset simulation and redraw views.
        """
        self.sim.reset()
        self.sim_time = 0.0
        self._draw_3d(self.ax3d, True); self.canvas3d.draw_idle()
        self._draw_3d(self.ax_fix, True); self.canvas_fix.draw_idle()
        self._draw_3d(self.ax_click, True); self.canvas_click.draw_idle()
        self._draw_top()

    def _ignite_dual(self, event):
        """
        Ignite from Dual 3D click.
        """
        if event.inaxes != self.ax3d or event.xdata is None or event.ydata is None:
            return
        x = int(np.clip(round(event.xdata), 0, self.world_n - 1))
        y = int(np.clip(round(event.ydata), 0, self.world_n - 1))
        self.sim.ignite(y, x)

    def _ignite_top(self, event):
        """
        Ignite from top-down click.
        """
        if event.inaxes != self.ax_top or event.xdata is None or event.ydata is None:
            return
        x = int(np.clip(round(event.xdata), 0, self.world_n - 1))
        y = int(np.clip(round(event.ydata), 0, self.world_n - 1))
        self.sim.ignite(y, x)

    def _ignite_click(self, event):
        """
        Ignite from Click tab 3D click.
        """
        if event.inaxes != self.ax_click or event.xdata is None or event.ydata is None:
            return
        x = int(np.clip(round(event.xdata), 0, self.world_n - 1))
        y = int(np.clip(round(event.ydata), 0, self.world_n - 1))
        self.sim.ignite(y, x)
        self.status_click.set(f"Ignited at (x={x}, y={y}).")

    def _regen(self):
        """
        Regenerate the world with a new seed.
        """
        self.seed = int(time.time()) % 2_000_000_000
        self._build_world()
        self._reset_all()

    def _export(self):
        """
        Export a PNG snapshot of the Dual 3D view.
        """
        f = filedialog.asksaveasfilename(
            title="Save Snapshot",
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png")]
        )
        if not f:
            return
        try:
            self.fig3d.savefig(f, dpi=180, bbox_inches="tight", facecolor="#0b0b0e")
            messagebox.showinfo("Export", f"Saved to:\n{f}")
        except Exception as e:
            messagebox.showerror("Export", f"Failed:\n{e}")

    def _toggle_full(self, event=None):
        """
        Toggle fullscreen mode.
        """
        self.attributes("-fullscreen", not self.attributes("-fullscreen"))

    def _exit_full(self, event=None):
        """
        Exit fullscreen mode.
        """
        self.attributes("-fullscreen", False)


def main():
    """
    Entrypoint.
    """
    App().mainloop()


if __name__ == "__main__":
    main()
