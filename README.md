# Christmas Tree ASCII

<div align="center">

**A rotating 3D Christmas tree made entirely from coloured ASCII characters.**

<img src="./preview.gif" alt="Animated preview of the ASCII Christmas tree" width="720">

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Pygame](https://img.shields.io/badge/Pygame-2.5+-FFD43B)](https://www.pygame.org/)

</div>

## Highlights

- Animated 3D point-cloud tree rendered with a dense ASCII character ramp
- Procedural branch whorls, trunk, garland, baubles, fairy lights, gifts, and star
- Depth-buffered rendering with diffuse lighting and soft light bloom
- Timed festive build-up with pause, restart, fullscreen, and screenshot controls
- 4K and seamless-loop recording modes for wallpapers and videos
- No external artwork or 3D models required

## Preview

The live window starts at 1000 x 720 and automatically plays the timed build-up.

Press **Space** to pause, **R** to restart, **S** to save a screenshot, or **Esc** to quit.

## Requirements

- Python 3.10 or newer
- NumPy
- Pygame
- FFmpeg only for recording videos

## Installation

```bash
git clone https://github.com/vignesh90431-boop/Christmas-Tree-ASCII.git
cd Christmas-Tree-ASCII
python -m venv .venv
```

### Windows

```powershell
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python christmas_tree.py
```

### macOS / Linux

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python christmas_tree.py
```

## Usage

### Live animation

```bash
python christmas_tree.py
```

```bash
# Start with the fully assembled tree
python christmas_tree.py --complete

# Open in fullscreen
python christmas_tree.py --fullscreen
```

### Record a video

FFmpeg must be available on your `PATH`.

```bash
# 20-second build-up at 30 FPS
python christmas_tree.py --record tree.mp4

# 4K build-up
python christmas_tree.py --record tree4k.mp4 --4k

# 4K seamless 40-second wallpaper loop
python christmas_tree.py --record wall.mp4 --wallpaper

# Custom duration and frame rate
python christmas_tree.py --record tree.mp4 --seconds 30 --fps 60
```

> Wallpaper mode hides the HUD and snaps all periodic motion to whole cycles for a clean loop.

## Controls

| Key | Action |
| --- | --- |
| `Space` | Pause or resume |
| `R` | Restart the animation |
| `S` | Save a screenshot |
| `Esc` | Quit |

## Project structure

```text
Christmas-Tree-ASCII/
├── christmas_tree.py
├── preview.gif
├── requirements.txt
└── README.md
```

## How it works

The renderer procedurally generates a collection of 3D points for the tree, decorations, lights, gifts, and star. Each frame:

1. The point cloud is rotated in 3D.
2. Points are projected onto a character grid.
3. A depth buffer determines visible surfaces.
4. Lighting and brightness select a glyph from the ASCII ramp.
5. Pygame renders glyph colours, emissive lights, and bloom effects.

## Contributing

Contributions are welcome. Feel free to open an issue for a bug or feature request, or submit a pull request with a focused improvement.
