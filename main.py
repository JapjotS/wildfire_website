"""
FastAPI static web server for the Wildfire Simulation Web App.

This module serves a single-page Three.js/WebGL application that simulates wildfire spread
on a procedurally generated terrain with randomly placed trees and a professional UI.

Key Features:
- Serves static files (HTML/CSS/JS) for a fully client-side, GPU-accelerated simulator.
- Keeps Python involvement simple and deployment-friendly.
- Avoids GPU/CUDA errors entirely by running the simulation in the browser (WebGL).
- Written with detailed comments to maximize clarity and maintainability, as requested.

How To Run:
1) Create a virtual environment (optional but recommended).
2) Install dependencies: `pip install fastapi uvicorn`
3) Place `index.html`, `styles.css`, and `app.js` inside a `static/` folder next to this file.
4) Run: `uvicorn main:app --reload --port 8000`
5) Open http://127.0.0.1:8000 in your browser.

Folder Structure:
  your_project/
  ├─ main.py
  └─ static/
     ├─ index.html
     ├─ styles.css
     └─ app.js

Why FastAPI?
- Tiny footprint, fast dev iteration.
- Cleanly serves static assets with almost no boilerplate.

Note:
- The simulation logic, rendering, and UI are client-side (JavaScript) for best performance and portability.
- You can later add API endpoints (e.g., to load real rasters, wind layers, or shapefiles).
"""

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse

# Create FastAPI application instance
app = FastAPI(
    title="Wildfire Web App Server",
    description="Serves the static Three.js wildfire simulator with UI.",
    version="1.0.0",
)

# Mount the ./static directory to serve index.html, scripts, and styles.
# This keeps deployment simple while enabling a professional, SPA-like experience.
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def root():
    """
    Redirect root (/) to the main single-page app (index.html).

    Returns:
        RedirectResponse: HTTP redirect to "/static/index.html"
    """
    return RedirectResponse(url="/static/index.html")
