# vinyl_player

Vinyl Images: https://drive.google.com/file/d/1hpotxt90btuKd4EB3r-V9qbu19Y3evOL/view?usp=share_link

stitched image example:
![Stitched image example](artifacts/stitched_image.png?raw=true "Stitched Image")

stitched image zoom example:
![Stitched image example](artifacts/stitched_image_zoom.png?raw=true "Stitched Image")


groove tracking example:
![groove tracking](artifacts/groove_tracking.png?raw=true "groove tracking Image")

groove tracking zoom example:
![groove tracking](artifacts/groove_tracking_zoom.png?raw=true "groove tracking Image")



## Extracting audio from the stitched image

```
pip install opencv-python numpy scipy matplotlib
python extract_audio.py artifacts/stitched_image.png --out audio_out
```

What it does:
1. Locks a comb onto all groove lines together (shared drift + pitch) so a groove can never jump to its neighbour.
2. Measures each groove's centre in every pixel column with sub-pixel precision (half-max edges of the bright line); dust blobs are rejected and interpolated.
3. Removes motion common to all grooves (stitching wobble / stage vibration), which only shows up below ~100 Hz.
4. Displacement → stylus velocity → RIAA de-emphasis → 8 kHz low-pass → 44.1 kHz WAV.

Outputs in `audio_out/`: `groove_XX.wav` (one per groove, ~0.65 s each), `all_grooves.wav` (back-to-back),
`analysis.png` (displacements, spectra, spectrogram), `tracking_overlay.png`, `displacements.npz`.

Sample rate along the groove = groove speed / pixel size = 957.557 mm × (33⅓/60) / (1.5 mm/640 px) ≈ 227 kHz.
If the images were taken at a smaller radius than the outer edge, pass `--circumference-mm` (2πr) or the pitch will be too high.
Useful flags: `--reverse` (scan direction), `--lowpass 0` (no low-pass), `--no-riaa`.

## Extracting audio from the raw frames (recommended)

```
python extract_audio_frames.py audio_images --out audio_frames_out
```

Uses all 598 frames in `audio_images/` instead of the pre-stitched image (~1 min):
- sub-pixel frame registration (normalised cross-correlation, x and y),
- every groove measured in every frame, overlapping frames averaged, frame-to-frame outliers (dust) rejected,
- solves jointly for per-frame offset/tilt and the fixed ~1 px optical bow inside each frame (lens + groove curvature), which otherwise shows up as a buzz at the frame-step rate,
- picks the playback direction automatically (`--direction auto`: the order in which notes attack sharply and decay slowly).

Result: 8 grooves × 0.78 s (+ 5 partial), per-frame measurement noise ≈ 0.23 px (0.5 µm).
