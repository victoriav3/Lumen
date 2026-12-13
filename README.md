# Lumen

**An interactive, gesture-controlled AR camera built with Python.**

Lumen transforms hand gestures into real-time visual effects using computer vision. Single-hand gestures apply full-screen filters, while two-hand gestures create dynamic, movable filter regions controlled by fingertip coordinates.

## Features

- Real-time tracking of 21 landmarks per hand.
- Custom finger-combination recognition.
- Single-hand full-screen filters.
- Two-hand dynamic filter regions.
- Independent fisheye glasses.
- Time portal displaying footage from three seconds in the past.
- Temporal gesture stabilisation.
- Live hand-tracking diagnostics.
- Fully local processing without paid APIs.

## Gesture controls

### Single hand

| Gesture | Effect |
|---|---|
| Point | Vintage |
| Middle finger | Pixelate |
| Peace | Monochrome |
| Rock | RGB glitch |
| Love | Pink tint |
| Shaka | Psychedelic |
| Open palm | Thermal |
| OK | Fisheye |
| L shape | Negative |
| Fist | Normal |

### Two hands

| Combination | Effect |
|---|---|
| L + L | Negative polygon |
| Palm + Palm | Monochrome panel |
| Point + Point | Glitch rectangle |
| Fist + Fist | Pixelated bubble |
| OK + OK | Fisheye glasses |
| L + Palm | Time portal |

## Technologies

- Python
- OpenCV
- MediaPipe
- NumPy

## Technical implementation

- 3D landmark-based gesture recognition using joint angles and relative distances.
- Computational geometry and convex hull generation.
- Dynamic binary image masking.
- Colour-space transformations.
- Non-linear image remapping.
- Timestamped frame buffering using a deque.
- Temporal gesture stabilisation.

## Installation

Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the MediaPipe Hand Landmarker model:

```powershell
mkdir models
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "models/hand_landmarker.task"
```

Run the application:

```powershell
python main.py
```

Press Q or Esc to exit.

## Roadmap

- [x] Real-time hand tracking
- [x] Custom gesture recognition
- [x] Full-screen filters
- [x] Dynamic filter regions
- [x] Fisheye glasses
- [x] Gesture stabilisation
- [x] Time portal
- [ ] Heart and triangle-shaped filters
- [ ] Photo capture and countdown
- [ ] Photo booth strips
- [ ] Video recording
- [ ] Customisable gesture mappings

## Acknowledgements

Hand landmark detection uses Google's MediaPipe Hand Landmarker model.

Inspired by interactive fingertip-controlled visual effects and creative coding experiments.

## Author

Victoria Veprek

Built as a creative exploration of computer vision, real-time image processing and human-computer interaction.