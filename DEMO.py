"""
Wildfire Risk & Simulation Demo (Tkinter + Matplotlib 3D)

This single-file Python program creates a full-screen Tkinter GUI with multiple tabs
to (1) visualize a pseudo "Google Earth"-like terrain, (2) estimate wildfire risk using
a simple NDVI-style metric on dummy satellite bands, and (3) simulate fire spread from
either a fixed ignition point or any user-selected point by clicking on the 3D map.

Key Features:
- Full-screen, multi-tab Tkinter UI (press F11 to toggle full screen, ESC to exit).
- "Overview 3D" tab: interactive 3D terrain with faux satellite texture and scattered trees.
- "Predict" tab: compute dummy NDVI (from random NIR/RED bands) and visualize fire risk.
- "Simulate: Fixed Start" tab: start a fire from a chosen predefined ignition.
- "Simulate: Click Start" tab: click on the terrain to place the ignition and simulate.
- Buttons: Predict Fire, Randomize Trees, Regenerate Terrain, Export Snapshot, etc.
- Simple cellular-automaton fire spread model that accounts for fuel (1 - NDVI), slope,
  moisture, wind, and randomness for a lively, game-like feel.

Dependencies:
- Python 3.8+ recommended
- tkinter (bundled with CPython on most platforms)
- numpy
- matplotlib
- pillow (PIL) — only used here for optional image export niceties (screenshots)

NOTE:
This is a DEMO. It uses randomly generated terrain and "satellite" bands.
The NDVI and the "Google Earth"-like surface are purely synthetic.
For a real system, replace the synthetic generators with real rasters.

Author: ChatGPT (GPT-5 Thinking)
"""

import os
import sys
import time
import math
import random
import threading
from dataclasses import dataclass

# --- Tkinter & Theming ---
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# --- Scientific / Plotting ---
import numpy as np

# Use TkAgg backend for embedding in Tkinter
import matplotlib
matplotlib.use("TkAgg")

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib import cm

# 3D support
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (needed for 3D projection)

# Optional (only for improved PNG export if desired)
try:
    from PIL import Image
except Exception:
    Image = None


# -------------------------------
# Utility / Model Helper Functions
# -------------------------------

def perlin_like_heightmap(n: int, octaves: int = 4, seed: int = None) -> np.ndarray:
    """
    Create a smooth "terrain-like" heightmap by summing sines/cosines of different frequencies.
    This is NOT true Perlin noise, but works well for a fast, dependency-free demo.

    Args:
        n: grid size (n x n).
        octaves: number of frequency bands to sum.
        seed: optional random seed for reproducibility.

    Returns:
        h: (n, n) normalized height values in [0, 1].
    """
    if seed is not None:
        np.random.seed(seed)

    # Create coordinate grids
    y, x = np.mgrid[0:n, 0:n]
    x = x / float(n)
    y = y / float(n)

    h = np.zeros((n, n), dtype=np.float64)

    # Sum multiple "octaves" of smooth patterns
    for k in range(1, octaves + 1):
        freq = 2 ** k
        phase_x = np.random.rand() * 2 * np.pi
        phase_y = np.random.rand() * 2 * np.pi
        amp = 1.0 / (k ** 1.2)

        # Combine sin/cos in two axes to create organic hills/valleys
        band = (
            np.sin(freq * x * 2 * np.pi + phase_x) * np.cos(freq * y * 2 * np.pi + phase_y)
        )
        h += amp * band

    # Normalize to [0, 1]
    h -= h.min()
    if h.max() > 0:
        h /= h.max()
    return h


def create_dummy_bands(n: int, seed: int = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate dummy NIR and RED bands with spatial correlation, akin to satellite bands.

    Args:
        n: grid size.
        seed: random seed.

    Returns:
        NIR, RED: two (n, n) arrays with values in [0, 1].
    """
    if seed is not None:
        np.random.seed(seed)

    base = perlin_like_heightmap(n, octaves=4, seed=seed)
    # Pretend vegetation clusters more in valleys or mid-elevation
    veg_factor = np.exp(-((base - 0.5) ** 2) / 0.08)

    # Make NIR higher where vegetation is stronger; RED higher where vegetation is weaker.
    NIR = np.clip(0.4 * base + 0.6 * veg_factor + 0.1 * np.random.rand(n, n), 0, 1)
    RED = np.clip(0.6 * base + 0.2 * (1 - veg_factor) + 0.2 * np.random.rand(n, n), 0, 1)

    # Normalize
    for band in (NIR, RED):
        band -= band.min()
        if band.max() > 0:
            band /= band.max()
    return NIR, RED


def compute_ndvi(nir: np.ndarray, red: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Compute a standard NDVI = (NIR - RED) / (NIR + RED + eps) safely.

    Args:
        nir: near-infrared band, same shape as red.
        red: red band.
        eps: small epsilon to avoid division by zero.

    Returns:
        ndvi: values in [-1, 1] (clipped).
    """
    ndvi = (nir - red) / (np.maximum(nir + red, eps))
    ndvi = np.clip(ndvi, -1.0, 1.0)
    return ndvi


def make_satellite_rgb(height: np.ndarray, ndvi: np.ndarray) -> np.ndarray:
    """
    Produce a pseudo "Google Earth"-like RGB texture.

    Strategy (very rough / artistic):
    - Use NDVI to tint greens (vegetation).
    - Use height to vary brightness and add rocky/grassy cues.
    - Return an (n, n, 3) array in [0, 1].

    Args:
        height: normalized terrain heights [0,1].
        ndvi: NDVI values [-1,1].

    Returns:
        rgb: composite image (n, n, 3) in [0,1].
    """
    h = np.clip(height, 0, 1)
    g = (ndvi - ndvi.min()) / max(1e-6, (ndvi.max() - ndvi.min()))  # scale to [0,1]
    g = g ** 1.2  # slight gamma for contrast

    # Base colors: mix brownish ground with green vegetation and a hint of blue shadows
    ground = np.stack([
        0.45 + 0.25 * h,   # R increases with height
        0.35 + 0.30 * (1 - h) * 0.5,  # G slightly lower in high areas
        0.30 + 0.20 * (1 - h)         # B darker overall; valleys a bit bluer
    ], axis=-1)

    # Vegetation overlay: stronger green where NDVI is high
    veg = np.stack([
        0.20 * g,          # small red component from vegetation
        0.60 * g + 0.05,   # dominant green
        0.20 * g           # small blue component from vegetation
    ], axis=-1)

    rgb = np.clip(ground * 0.7 + veg * 0.9, 0, 1)
    return rgb


def slope_from_height(height: np.ndarray, cell_size: float = 1.0) -> np.ndarray:
    """
    Compute a crude slope magnitude using central differences.

    Args:
        height: (n, n) normalized heights.
        cell_size: grid spacing.

    Returns:
        slope: (n, n) non-negative array of slope magnitudes.
    """
    gy, gx = np.gradient(height, cell_size)
    slope = np.sqrt(gx ** 2 + gy ** 2)
    # Normalize slope roughly to [0,1] for convenience
    if slope.max() > 0:
        slope /= slope.max()
    return slope


def random_tree_positions(height: np.ndarray, ndvi: np.ndarray, count: int = 600, seed: int = None):
    """
    Choose random tree locations biased by NDVI (more trees where vegetation healthier)
    and by height (fewer trees at highest peaks).

    Args:
        height: (n, n) terrain
        ndvi: (n, n)
        count: number of trees
        seed: random seed

    Returns:
        list of (y, x) integer indices for trees
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    n = height.shape[0]
    # Build a weight map for sampling
    nd = (ndvi + 1) / 2  # [-1,1] -> [0,1]
    wt = nd * (0.6 + 0.4 * (1 - height))  # prefer vegetated lower/mid elevations
    wt = wt / (wt.sum() + 1e-9)

    # Flatten indices and sample without replacement where possible
    flat_idx = np.arange(n * n)
    # Safety: if count exceeds total cells, clip
    k = min(count, n * n)
    chosen = np.random.choice(flat_idx, size=k, replace=False, p=wt.ravel())
    ys, xs = np.unravel_index(chosen, (n, n))
    return list(zip(ys.tolist(), xs.tolist()))


# -------------------------------
# Fire Simulation Engine
# -------------------------------

@dataclass
class Wind:
    """Simple wind vector container. dx positive = east, dy positive = south."""
    dx: float = 0.0
    dy: float = 0.0


class FireSimulator:
    """
    Very simple cellular automaton fire spread model on a grid.

    States:
        0: unburned fuel
        1: burning
        2: burned / ash

    Transition probabilities depend on:
    - Fuel amount ~ (1 - NDVI_scaled)
    - Local slope (higher slope -> faster spread)
    - Wind alignment (cells downwind ignite easier)
    - Moisture (user control): higher moisture suppresses ignition
    - Randomness: adds variability for a "game-like" feel
    """

    def __init__(self, height: np.ndarray, ndvi: np.ndarray):
        self.height = height
        self.ndvi = ndvi
        self.n = height.shape[0]

        # Scale NDVI to [0,1] for "fuel inverse"
        self.fuel_map = 1.0 - (np.clip(ndvi, -1, 1) + 1.0) / 2.0  # high ndvi -> low fuel
        self.slope = slope_from_height(height)

        # State grid
        self.state = np.zeros((self.n, self.n), dtype=np.int8)

        # Burn timers: how long a cell stays in "burning" state before becoming burned
        self.burn_time = np.zeros((self.n, self.n), dtype=np.float32)

        # Parameters
        self.base_ignite = 0.32        # base ignition chance
        self.burn_duration = 4.0       # seconds a cell burns
        self.moisture = 0.2            # 0 (very dry) .. 1 (very wet)
        self.wind = Wind(0.0, 0.0)
        self.dt = 0.25                 # simulation step seconds

        # Neighbors (8-connected)
        self.neigh = [(-1, -1), (-1, 0), (-1, 1),
                      (0, -1),          (0, 1),
                      (1, -1),  (1, 0), (1, 1)]

        self._running = False

    def reset(self):
        """Reset the simulation state to all unburned."""
        self.state.fill(0)
        self.burn_time.fill(0.0)

    def ignite(self, y: int, x: int):
        """Manually ignite a cell (if within bounds)."""
        if 0 <= y < self.n and 0 <= x < self.n:
            self.state[y, x] = 1
            self.burn_time[y, x] = self.burn_duration

    def set_wind(self, dx: float, dy: float):
        """Set wind vector (dx, dy)."""
        self.wind = Wind(dx, dy)

    def set_moisture(self, m: float):
        """Set moisture level in [0,1]. Higher means harder to ignite."""
        self.moisture = float(np.clip(m, 0.0, 1.0))

    def set_step_dt(self, dt: float):
        """Set simulation time step, seconds."""
        self.dt = max(0.01, float(dt))

    def step(self):
        """Advance simulation by one time step."""
        n = self.n

        # Track next state based on current
        next_state = self.state.copy()
        next_burn = self.burn_time.copy()

        # Precompute a simple wind alignment map per neighbor direction
        # Normalize wind vector
        wnorm = math.hypot(self.wind.dx, self.wind.dy)
        wdx = self.wind.dx / wnorm if wnorm > 1e-6 else 0.0
        wdy = self.wind.dy / wnorm if wnorm > 1e-6 else 0.0

        # Iterate over burning cells to potentially ignite neighbors
        burning_y, burning_x = np.where(self.state == 1)
        for cy, cx in zip(burning_y, burning_x):
            # Count down burn timer, and transition to burned when finished
            next_burn[cy, cx] -= self.dt
            if next_burn[cy, cx] <= 0:
                next_state[cy, cx] = 2
                next_burn[cy, cx] = 0.0

            # Try to ignite neighbors
            for dy, dx in self.neigh:
                ny, nx = cy + dy, cx + dx
                if not (0 <= ny < n and 0 <= nx < n):
                    continue
                if self.state[ny, nx] != 0:  # already burning/burned
                    continue

                # Fuel (0..1): higher means easier to ignite
                fuel = self.fuel_map[ny, nx]

                # Slope bonus: prefer spread uphill a bit (very rough)
                # Compare heights; if neighbor higher, small bonus
                dh = self.height[ny, nx] - self.height[cy, cx]
                slope_bonus = 1.0 + 0.5 * max(0.0, dh) + 0.25 * self.slope[ny, nx]

                # Wind alignment bonus: dot(neighbor_dir, wind_dir) in [-1,1] -> map to [0.5, 1.5]
                ndx = dx
                ndy = dy
                # Unit vector of neighbor direction
                nnorm = math.hypot(ndx, ndy)
                ndxu = ndx / nnorm
                ndyu = ndy / nnorm
                dot = ndxu * wdx + ndyu * wdy
                wind_bonus = 1.0 + 0.5 * dot  # in [0.5, 1.5]

                # Moisture penalty: 0 (dry) -> 1.0, 1 (wet) -> 0.2
                moist_mul = 1.0 - 0.8 * self.moisture

                # Random jitter for game-like variability
                jitter = 0.85 + 0.30 * random.random()

                # Ignite probability
                p_ignite = self.base_ignite * fuel * slope_bonus * wind_bonus * moist_mul * jitter
                # Soft clamp
                p_ignite = max(0.0, min(0.95, p_ignite))

                if random.random() < p_ignite:
                    next_state[ny, nx] = 1
                    next_burn[ny, nx] = self.burn_duration

        self.state = next_state
        self.burn_time = next_burn

    def get_fire_mask(self) -> np.ndarray:
        """
        Return a float mask for visualization:
            0.0 = unburned
            0.5 = burning
            1.0 = burned
        """
        mask = np.zeros_like(self.state, dtype=np.float32)
        mask[self.state == 1] = 0.5
        mask[self.state == 2] = 1.0
        return mask


# -------------------------------
# Main Tkinter App
# -------------------------------

class WildfireApp(tk.Tk):
    """
    The main Tkinter application that manages tabs, rendering, and user interactions.

    Tabs:
      1) "Overview 3D": Pseudo Google-Earth 3D with trees, buttons for regeneration & snapshot.
      2) "Predict": Compute dummy NDVI and render a risk heatmap + 'Predict Fire' action.
      3) "Simulate: Fixed Start": Select a predefined ignition and simulate.
      4) "Simulate: Click Start": Click on the 3D map to place the ignition and simulate.

    Press F11 to toggle full-screen; ESC to exit full-screen.
    """

    def __init__(self):
        super().__init__()
        self.title("Wildfire Risk & Simulation Demo")

        # Full screen config (start full screen; user can toggle)
        # On Windows/Linux: you can use zoomed OR fullscreen. We'll use fullscreen for consistency.
        self.attributes("-fullscreen", True)

        # App state parameters
        self.grid_size = 120  # n x n terrain grid
        self.seed = int(time.time()) % 2_000_000_000
        self.height = perlin_like_heightmap(self.grid_size, octaves=5, seed=self.seed)
        self.NIR, self.RED = create_dummy_bands(self.grid_size, seed=self.seed + 7)
        self.NDVI = compute_ndvi(self.NIR, self.RED)
        self.rgb = make_satellite_rgb(self.height, self.NDVI)

        # Trees
        self.tree_coords = random_tree_positions(self.height, self.NDVI, count=900, seed=self.seed + 13)

        # Fire simulator
        self.sim = FireSimulator(self.height, self.NDVI)

        # Wind default (slight breeze to the SE)
        self.sim.set_wind(dx=0.7, dy=0.4)

        # UI variables
        self._animating_fixed = False
        self._animating_click = False
        self._rotation_enabled = False

        # Create widgets
        self._build_menu_bar()
        self._build_notebook_tabs()

        # Key bindings for convenience
        self.bind("<Escape>", self._exit_fullscreen)
        self.bind("<F11>", self._toggle_fullscreen)

    # ---------------------------
    # Full-screen helpers
    # ---------------------------
    def _toggle_fullscreen(self, event=None):
        """Toggle full-screen attribute on/off."""
        is_full = self.attributes("-fullscreen")
        self.attributes("-fullscreen", not is_full)

    def _exit_fullscreen(self, event=None):
        """Exit full screen."""
        self.attributes("-fullscreen", False)

    # ---------------------------
    # Menu / Toolbar
    # ---------------------------
    def _build_menu_bar(self):
        """Top controls bar with a couple of quick actions."""
        bar = ttk.Frame(self, padding=(10, 8))
        bar.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(bar, text="Toggle Full Screen (F11)", command=self._toggle_fullscreen).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="Exit Full Screen (ESC)", command=self._exit_fullscreen).pack(side=tk.LEFT, padx=4)

        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=12)

        ttk.Button(bar, text="Regenerate Terrain", command=self._regenerate_world).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="Randomize Trees", command=self._randomize_trees).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="Export Snapshot", command=self._export_snapshot).pack(side=tk.LEFT, padx=4)

        self.rotate_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Auto-Rotate 3D", variable=self.rotate_var, command=self._toggle_rotation).pack(side=tk.LEFT, padx=8)

        ttk.Label(bar, text="Tip: Click the 3D map in 'Click Start' tab to ignite.").pack(side=tk.RIGHT)

    # ---------------------------
    # Tabs
    # ---------------------------
    def _build_notebook_tabs(self):
        """Create the Notebook and tabs."""
        self.nb = ttk.Notebook(self)
        self.nb.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Tab 1: Overview 3D
        self.tab_overview = ttk.Frame(self.nb)
        self.nb.add(self.tab_overview, text="Overview 3D")
        self._build_tab_overview(self.tab_overview)

        # Tab 2: Predict
        self.tab_predict = ttk.Frame(self.nb)
        self.nb.add(self.tab_predict, text="Predict")
        self._build_tab_predict(self.tab_predict)

        # Tab 3: Simulate Fixed
        self.tab_fixed = ttk.Frame(self.nb)
        self.nb.add(self.tab_fixed, text="Simulate: Fixed Start")
        self._build_tab_simulate_fixed(self.tab_fixed)

        # Tab 4: Simulate Click
        self.tab_click = ttk.Frame(self.nb)
        self.nb.add(self.tab_click, text="Simulate: Click Start")
        self._build_tab_simulate_click(self.tab_click)

    # ---------------------------
    # Tab: Overview 3D
    # ---------------------------
    def _build_tab_overview(self, parent: ttk.Frame):
        """
        Build the "Overview 3D" tab with a 3D surface, trees scatter, and some controls.
        The 3D view is shared conceptually with simulation tabs, but each tab has its own figure/axes.
        """
        top = ttk.Frame(parent)
        top.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(top)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        right = ttk.Frame(top, padding=10)
        right.pack(side=tk.RIGHT, fill=tk.Y)

        # --- Matplotlib Figure (3D) ---
        self.fig_overview = Figure(figsize=(6, 4), dpi=100)
        self.ax_overview = self.fig_overview.add_subplot(111, projection="3d")
        self.ax_overview.set_title("Terrain + Trees (Pseudo Google-Earth Texture)", pad=12)
        self.canvas_overview = FigureCanvasTkAgg(self.fig_overview, master=left)
        self.canvas_overview.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Initial draw
        self._draw_3d_scene(self.ax_overview, show_fire=False)
        self.canvas_overview.draw_idle()

        # --- Controls ---
        ttk.Label(right, text="Overview Controls", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 8))

        ttk.Button(right, text="Predict Fire (from NDVI)", command=self._predict_button_action).pack(fill=tk.X, pady=4)
        ttk.Button(right, text="Regenerate Terrain", command=self._regenerate_world).pack(fill=tk.X, pady=4)
        ttk.Button(right, text="Randomize Trees", command=self._randomize_trees).pack(fill=tk.X, pady=4)
        ttk.Button(right, text="Export Snapshot", command=self._export_snapshot).pack(fill=tk.X, pady=4)

        ttk.Separator(right).pack(fill=tk.X, pady=8)
        ttk.Label(right, text="Camera Hints:\n- Drag to rotate\n- Scroll to zoom\n- Hold right-click to pan", justify="left").pack(anchor="w")

    # ---------------------------
    # Tab: Predict
    # ---------------------------
    def _build_tab_predict(self, parent: ttk.Frame):
        """
        Build the "Predict" tab showing NDVI, derived risk, and actions.
        """
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.BOTH, expand=True)

        # Left: Figure
        left = ttk.Frame(frame)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.fig_pred = Figure(figsize=(5, 4), dpi=100)
        self.ax_pred = self.fig_pred.add_subplot(111)
        self.ax_pred.set_title("Wildfire Risk (lower NDVI = higher risk)")

        self.canvas_pred = FigureCanvasTkAgg(self.fig_pred, master=left)
        self.canvas_pred.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Initial risk draw
        self._draw_risk_map()

        # Right controls
        right = ttk.Frame(frame, padding=10)
        right.pack(side=tk.RIGHT, fill=tk.Y)

        ttk.Label(right, text="Risk Prediction", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 8))
        ttk.Label(right, text="This uses a dummy NDVI to estimate fuel dryness.\nRed = higher risk.").pack(anchor="w")

        ttk.Button(right, text="Predict Fire", command=self._predict_button_action).pack(fill=tk.X, pady=6)
        ttk.Button(right, text="Refresh NDVI", command=self._refresh_ndvi).pack(fill=tk.X, pady=6)

        ttk.Separator(right).pack(fill=tk.X, pady=8)
        ttk.Label(right, text="Tip: Switch to a simulation tab to watch spread.").pack(anchor="w")

    # ---------------------------
    # Tab: Simulate (Fixed Start)
    # ---------------------------
    def _build_tab_simulate_fixed(self, parent: ttk.Frame):
        """
        Fixed ignition tab — choose from a few predefined start points and simulate fire spread.
        """
        top = ttk.Frame(parent)
        top.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(top)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        right = ttk.Frame(top, padding=10)
        right.pack(side=tk.RIGHT, fill=tk.Y)

        # --- Figure 3D ---
        self.fig_fixed = Figure(figsize=(6, 4), dpi=100)
        self.ax_fixed = self.fig_fixed.add_subplot(111, projection="3d")
        self.ax_fixed.set_title("Simulation - Fixed Ignition", pad=12)
        self.canvas_fixed = FigureCanvasTkAgg(self.fig_fixed, master=left)
        self.canvas_fixed.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._draw_3d_scene(self.ax_fixed, show_fire=True)  # include fire overlay (currently none)
        self.canvas_fixed.draw_idle()

        # --- Controls ---
        ttk.Label(right, text="Simulation Controls (Fixed Start)", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 8))

        # Predefined ignition points near interesting spots
        pts = [
            ("Valley Center", self.grid_size // 2, self.grid_size // 2),
            ("North Ridge", int(self.grid_size * 0.20), int(self.grid_size * 0.60)),
            ("South Slope", int(self.grid_size * 0.80), int(self.grid_size * 0.40)),
            ("Forest Patch", int(self.grid_size * 0.65), int(self.grid_size * 0.72)),
        ]
        self.fixed_points = pts

        ttk.Label(right, text="Ignition Point:").pack(anchor="w")
        self.fixed_choice = tk.StringVar(value=pts[0][0])
        fixed_combo = ttk.Combobox(right, textvariable=self.fixed_choice, values=[p[0] for p in pts], state="readonly")
        fixed_combo.pack(fill=tk.X, pady=4)

        ttk.Label(right, text="Moisture (0 dry .. 1 wet):").pack(anchor="w", pady=(6, 0))
        self.moisture_scale_fixed = tk.DoubleVar(value=self.sim.moisture)
        ttk.Scale(right, from_=0.0, to=1.0, orient=tk.HORIZONTAL, variable=self.moisture_scale_fixed).pack(fill=tk.X)

        ttk.Label(right, text="Wind (dx, dy):").pack(anchor="w", pady=(8, 0))
        wind_box = ttk.Frame(right)
        wind_box.pack(fill=tk.X, pady=2)
        self.wind_dx_fixed = tk.DoubleVar(value=self.sim.wind.dx)
        self.wind_dy_fixed = tk.DoubleVar(value=self.sim.wind.dy)
        ttk.Entry(wind_box, width=6, textvariable=self.wind_dx_fixed).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Entry(wind_box, width=6, textvariable=self.wind_dy_fixed).pack(side=tk.LEFT)

        ttk.Label(right, text="Step dt (s):").pack(anchor="w", pady=(8, 0))
        self.dt_fixed = tk.DoubleVar(value=self.sim.dt)
        ttk.Entry(right, textvariable=self.dt_fixed).pack(fill=tk.X)

        btn_box = ttk.Frame(right)
        btn_box.pack(fill=tk.X, pady=10)
        ttk.Button(btn_box, text="Start", command=self._start_fixed).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btn_box, text="Pause", command=self._pause_fixed).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btn_box, text="Reset", command=self._reset_sim).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

    # ---------------------------
    # Tab: Simulate (Click Start)
    # ---------------------------
    def _build_tab_simulate_click(self, parent: ttk.Frame):
        """
        Click-to-ignite simulation tab: user clicks on the 3D map to define a new ignition point.
        """
        top = ttk.Frame(parent)
        top.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(top)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        right = ttk.Frame(top, padding=10)
        right.pack(side=tk.RIGHT, fill=tk.Y)

        # --- Figure 3D ---
        self.fig_click = Figure(figsize=(6, 4), dpi=100)
        self.ax_click = self.fig_click.add_subplot(111, projection="3d")
        self.ax_click.set_title("Simulation - Click to Ignite (on the surface)", pad=12)
        self.canvas_click = FigureCanvasTkAgg(self.fig_click, master=left)
        self.canvas_click.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Draw initial scene
        self._draw_3d_scene(self.ax_click, show_fire=True)
        self.canvas_click.draw_idle()

        # Connect a click handler (matplotlib pick on 3D is tricky; we'll approximate by xy -> nearest cell)
        self.fig_click.canvas.mpl_connect("button_press_event", self._on_click_ignite)

        # --- Controls ---
        ttk.Label(right, text="Simulation Controls (Click Start)", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 8))

        ttk.Label(right, text="Moisture (0 dry .. 1 wet):").pack(anchor="w")
        self.moisture_scale_click = tk.DoubleVar(value=self.sim.moisture)
        ttk.Scale(right, from_=0.0, to=1.0, orient=tk.HORIZONTAL, variable=self.moisture_scale_click).pack(fill=tk.X)

        ttk.Label(right, text="Wind (dx, dy):").pack(anchor="w", pady=(8, 0))
        wind_box = ttk.Frame(right)
        wind_box.pack(fill=tk.X, pady=2)
        self.wind_dx_click = tk.DoubleVar(value=self.sim.wind.dx)
        self.wind_dy_click = tk.DoubleVar(value=self.sim.wind.dy)
        ttk.Entry(wind_box, width=6, textvariable=self.wind_dx_click).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Entry(wind_box, width=6, textvariable=self.wind_dy_click).pack(side=tk.LEFT)

        ttk.Label(right, text="Step dt (s):").pack(anchor="w", pady=(8, 0))
        self.dt_click = tk.DoubleVar(value=self.sim.dt)
        ttk.Entry(right, textvariable=self.dt_click).pack(fill=tk.X)

        btn_box = ttk.Frame(right)
        btn_box.pack(fill=tk.X, pady=10)
        ttk.Button(btn_box, text="Start", command=self._start_click).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btn_box, text="Pause", command=self._pause_click).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btn_box, text="Reset", command=self._reset_sim).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        self.click_status = tk.StringVar(value="Click on the 3D surface to place ignition.")
        ttk.Label(right, textvariable=self.click_status, wraplength=220).pack(anchor="w", pady=(6, 2))

    # ---------------------------
    # Rendering Helpers
    # ---------------------------
    def _draw_3d_scene(self, ax, show_fire: bool):
        """
        Draw a 3D terrain surface with a texture-like color, trees as a scatter, and optional fire.
        We use a low-ish stride to keep rendering interactive.
        """
        ax.clear()
        ax.set_box_aspect((1, 1, 0.3))  # squash z for a more Earth-like look
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Elevation")

        n = self.grid_size
        Y, X = np.mgrid[0:n, 0:n]
        Z = self.height

        # Downsample stride for performance if needed
        stride = max(1, n // 120)  # dynamic stride
        xds = X[::stride, ::stride]
        yds = Y[::stride, ::stride]
        zds = Z[::stride, ::stride]
        rgbds = self.rgb[::stride, ::stride, :]

        # Plot surface with facecolors from our pseudo satellite texture
        ax.plot_surface(xds, yds, zds, facecolors=rgbds, linewidth=0, antialiased=True, shade=False)

        # Trees: plot as a green scatter floating slightly above terrain
        if self.tree_coords:
            ty = np.array([p[0] for p in self.tree_coords])
            tx = np.array([p[1] for p in self.tree_coords])
            tz = self.height[ty, tx] + 0.01
            ax.scatter(tx, ty, tz, s=6, depthshade=True, alpha=0.9, c="g")

        # Optional fire mask overlay: show burning (orange) and burned (charcoal)
        if show_fire:
            fire_mask = self.sim.get_fire_mask()
            by, bx = np.where(fire_mask == 0.5)  # burning
            if len(by) > 0:
                bz = self.height[by, bx] + 0.02
                ax.scatter(bx, by, bz, s=12, depthshade=True, alpha=0.95, c="orange")
            ky, kx = np.where(fire_mask == 1.0)  # burned
            if len(ky) > 0:
                kz = self.height[ky, kx] + 0.005
                ax.scatter(kx, ky, kz, s=8, depthshade=True, alpha=0.8, c="dimgray")

        # Camera angle for a dramatic angle
        ax.view_init(elev=45, azim=-60)
        ax.set_title(ax.get_title(), pad=12)

    def _draw_risk_map(self):
        """
        Show a simple risk heatmap derived from NDVI (low NDVI -> high risk).
        """
        self.ax_pred.clear()
        risk = 1.0 - (np.clip(self.NDVI, -1, 1) + 1.0) / 2.0  # high where NDVI low
        im = self.ax_pred.imshow(risk, cmap="inferno", origin="lower")
        self.ax_pred.set_title("Wildfire Risk (Red = Higher)")
        self.fig_pred.colorbar(im, ax=self.ax_pred, fraction=0.046, pad=0.04)
        self.canvas_pred.draw_idle()

    # ---------------------------
    # Button Actions / Commands
    # ---------------------------
    def _predict_button_action(self):
        """
        Handle 'Predict Fire' button — here we simply refresh the risk map and
        briefly flash a message. In real apps, this could run a model.
        """
        self._draw_risk_map()
        messagebox.showinfo("Predict Fire", "Risk map updated using dummy NDVI.\nSwitch to a simulation tab to see spread.")

    def _refresh_ndvi(self):
        """Regenerate dummy NIR/RED and recompute NDVI; update textures and risk."""
        self.NIR, self.RED = create_dummy_bands(self.grid_size, seed=int(time.time()) % 2_000_000_000)
        self.NDVI = compute_ndvi(self.NIR, self.RED)
        self.rgb = make_satellite_rgb(self.height, self.NDVI)
        # Update trees and sim model (fuel map depends on NDVI)
        self._randomize_trees()
        self.sim = FireSimulator(self.height, self.NDVI)
        # Redraw tabs
        self._redraw_all_3d()
        self._draw_risk_map()

    def _regenerate_world(self):
        """Regenerate terrain and all derived data."""
        self.seed = int(time.time()) % 2_000_000_000
        self.height = perlin_like_heightmap(self.grid_size, octaves=5, seed=self.seed)
        self.NIR, self.RED = create_dummy_bands(self.grid_size, seed=self.seed + 7)
        self.NDVI = compute_ndvi(self.NIR, self.RED)
        self.rgb = make_satellite_rgb(self.height, self.NDVI)
        self.tree_coords = random_tree_positions(self.height, self.NDVI, count=900, seed=self.seed + 13)
        self.sim = FireSimulator(self.height, self.NDVI)
        self._redraw_all_3d()
        self._draw_risk_map()

    def _randomize_trees(self):
        """Recompute tree positions."""
        self.tree_coords = random_tree_positions(self.height, self.NDVI, count=900, seed=int(time.time()))
        self._redraw_all_3d()

    def _export_snapshot(self):
        """
        Export a PNG snapshot of the current Overview 3D figure.
        Users can choose a location. The click/canvas 3D could be exported similarly if desired.
        """
        fpath = filedialog.asksaveasfilename(
            title="Save Snapshot",
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png")]
        )
        if not fpath:
            return
        try:
            self.fig_overview.savefig(fpath, dpi=160, bbox_inches="tight")
            messagebox.showinfo("Export Snapshot", f"Saved snapshot to:\n{fpath}")
        except Exception as e:
            messagebox.showerror("Export Snapshot", f"Failed to save: {e}")

    def _toggle_rotation(self):
        """
        Toggle automatic camera rotation on the Overview tab (lightweight 'game-like' touch).
        """
        self._rotation_enabled = bool(self.rotate_var.get())
        if self._rotation_enabled:
            self._animate_rotation_step()

    def _animate_rotation_step(self):
        """
        If enabled, rotate the 3D camera a bit and schedule next rotation.
        """
        if not self._rotation_enabled:
            return
        try:
            # Bump azimuth by a small angle
            elev, azim = self.ax_overview.elev, self.ax_overview.azim
            self.ax_overview.view_init(elev=elev, azim=(azim + 1) % 360)
            self.canvas_overview.draw_idle()
        except Exception:
            pass
        # Schedule next step
        self.after(50, self._animate_rotation_step)

    def _redraw_all_3d(self):
        """Redraw all 3D scenes to reflect new terrain/trees/fire states."""
        # Overview
        self._draw_3d_scene(self.ax_overview, show_fire=False)
        self.canvas_overview.draw_idle()

        # Fixed
        self._draw_3d_scene(self.ax_fixed, show_fire=True)
        self.canvas_fixed.draw_idle()

        # Click
        self._draw_3d_scene(self.ax_click, show_fire=True)
        self.canvas_click.draw_idle()

    # ---------------------------
    # Simulation (Fixed Start)
    # ---------------------------
    def _start_fixed(self):
        """Start the fixed-ignition simulation loop."""
        # Update parameters from controls
        self.sim.set_moisture(self.moisture_scale_fixed.get())
        self.sim.set_wind(self.wind_dx_fixed.get(), self.wind_dy_fixed.get())
        self.sim.set_step_dt(self.dt_fixed.get())

        # Reset and ignite the chosen point
        self.sim.reset()
        name = self.fixed_choice.get()
        for label, y, x in self.fixed_points:
            if label == name:
                self.sim.ignite(y, x)
                break

        if not self._animating_fixed:
            self._animating_fixed = True
            self._animate_fixed_step()

    def _animate_fixed_step(self):
        """One animation step for fixed-ignition tab."""
        if not self._animating_fixed:
            return
        self.sim.step()
        self._draw_3d_scene(self.ax_fixed, show_fire=True)
        self.canvas_fixed.draw_idle()
        # Schedule next frame
        self.after(int(self.sim.dt * 1000), self._animate_fixed_step)

    def _pause_fixed(self):
        """Pause fixed simulation."""
        self._animating_fixed = False

    # ---------------------------
    # Simulation (Click Start)
    # ---------------------------
    def _start_click(self):
        """Start the click-ignition simulation loop."""
        self.sim.set_moisture(self.moisture_scale_click.get())
        self.sim.set_wind(self.wind_dx_click.get(), self.wind_dy_click.get())
        self.sim.set_step_dt(self.dt_click.get())

        if not self._animating_click:
            self._animating_click = True
            self._animate_click_step()

    def _animate_click_step(self):
        """One animation step for click-ignition tab."""
        if not self._animating_click:
            return
        self.sim.step()
        self._draw_3d_scene(self.ax_click, show_fire=True)
        self.canvas_click.draw_idle()
        self.after(int(self.sim.dt * 1000), self._animate_click_step)

    def _pause_click(self):
        """Pause click simulation."""
        self._animating_click = False

    def _reset_sim(self):
        """Reset simulation state and refresh both simulation 3D views."""
        self.sim.reset()
        self._draw_3d_scene(self.ax_fixed, show_fire=True)
        self.canvas_fixed.draw_idle()
        self._draw_3d_scene(self.ax_click, show_fire=True)
        self.canvas_click.draw_idle()

    def _on_click_ignite(self, event):
        """
        Handle mouse click on the 3D figure in the "Click Start" tab.

        We approximate the mapping from 2D click to nearest (x,y) grid cell by using the data
        coords in the 3D Axes (mpl provides xdata/ydata for 3D too, albeit approximate).
        """
        if event.inaxes != self.ax_click:
            return
        if event.xdata is None or event.ydata is None:
            self.click_status.set("Click within the 3D area (couldn't read coordinates).")
            return

        # Clamp to grid
        x = int(np.clip(round(event.xdata), 0, self.grid_size - 1))
        y = int(np.clip(round(event.ydata), 0, self.grid_size - 1))

        # Ignite here
        self.sim.ignite(y, x)
        self.click_status.set(f"Ignited at (x={x}, y={y}). Press Start to run or keep clicking to add spots.")
        # Update view immediately to show the ignition point
        self._draw_3d_scene(self.ax_click, show_fire=True)
        self.canvas_click.draw_idle()


# -------------------------------
# Main Entrypoint
# -------------------------------

def main():
    """
    Entrypoint for the Wildfire GUI demo.

    Usage:
        python wildfire_gui.py

    Shortcuts:
        F11 -> Toggle full screen
        ESC -> Exit full screen
    """
    app = WildfireApp()
    app.mainloop()


if __name__ == "__main__":
    main()
