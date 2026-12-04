# Becker Bearings screen UI

The developer screen runs with the compute layer in a background worker and a
single active lens. From the repository root:

```bat
begin.bat
```

## Screen layout

The window has a header and footer around a 2×2 panel grid. The top-left panel
shows lens-specific information and the top-right panel previews the current
tactile grip frame. The bottom-left panel contains the searchable debug-layer
browser, and the bottom-right panel shows the lens view.

The debug panel remembers the last selected layer and collapsed groups and
starts with them on the next run. The command line can choose the initial kind
of layer if no saved selection exists:

```bat
begin.bat --depth-view disparity
begin.bat --depth-view point-cloud
```

The **CREStereo obstacle grid** layer appears after the first background
CREStereo result. It shows that grid alone, before OpenCV cells fill its unknown
areas. The panel shows the source result age, and the trace metadata includes
the source frame timestamp.

The **CREStereo disparity** layer shows the disparity from that same completed
background frame, with the same color scale as the OpenCV disparity layer.
The **CREStereo point cloud** layer shows 3D points derived from that CREStereo
disparity, colored by their disparity values.
The **CREStereo classified point cloud** uses the grid’s per-point decision:
green is floor, red is obstacle, magenta is danger, amber is a far-range hint,
blue-gray is outside the map, and gray is rejected or otherwise unknown.
Its metadata includes counts and the exact height/rejection rules used for each
class, so the colors describe the point-level interpretation rather than only
the final cell that happened to contain a point.
The **CREStereo floor fit** layer reports whether that frame found a fresh
floor, the floor plane used by the grid, the fit's inlier count, and the gap
since the previous CREStereo source frame. The **CREStereo frame integration**
layer reports how many obstacle, floor, and danger cells that frame observed.
These layers use the source frame timestamp shown above the Debug Panel view.

### Saving a CREStereo diagnostic case

The developer UI can save one self-contained case with **Ctrl+Shift+D**. This
is opt-in; normal runs do not write diagnostic files. The case is saved under
`src/compute/stereo_out/diagnostic_cases/` by default, with the output location
configurable as `debug.diagnostic_cases_dir` in `src/compute/config.json`.

The exporter saves the current stereo pair, the exact stereo pair belonging to
the published background CREStereo result when it is available, the disparity
image, a color-coordinated `crestereo_classified_cloud.png` overlay showing
each sample at its source-image location, colored point clouds, the complete
immutable trace in `trace.npz`, the
effective configuration and model/calibration hashes in `metadata.json`, and a
`report.md` template. CREStereo runs in the background, so the metadata keeps
the current frame and CREStereo source timestamp separate.

When the recording is paused, the shortcut queues the export for the next
processed frame; press `L` once to process that frame. Fill in `report.md` with
what the scene contains, what should be classified differently, and rough
image regions if useful, then send the case directory or a zip of it.

The point-cloud view shows the latest processed frame and preserves its camera
view as frames arrive. In the 3D view, left-drag orbits, Ctrl+left-drag pans,
the mouse wheel zooms, and Reset view returns to a camera-perspective view from
the fitted camera height, aimed at the floor ahead of the camera. Use `[` or
`-` to reduce point size and `]`, `=`, or `+` to increase it; the size is
remembered across restarts. Once the compute layer has a usable floor fit, the
points are rotated into gravity coordinates so the floor is horizontal at Y=0
and the view reports the gravity-aligned state.

Arguments may be passed through to the application. By default it replays the
configured stereo recording; use `begin.bat --camera` for the physical stereo
camera or `begin.bat --recording <name>` to choose a recording.

## LAN remote window

Use `begin.bat --remote` to serve one authenticated browser view of the Qt
window to another device on the same local network. The console prints one URL
for the host laptop and another for the same Wi-Fi network. Use the
`127.0.0.1` URL on the host laptop and the private Wi-Fi URL on the other
device. The browser receives JPEG frames made with `ScreenShell.grab()` and sends mouse, touch,
wheel, and keyboard events back to the Qt window. No audio is streamed and no
second browser UI is maintained.

The service is intended for a trusted private Wi-Fi network. It is not an
internet relay. Only one browser client can control the window at a time. The
remote server can use another port with `begin.bat --remote --remote-port 8766`.

The Wi-Fi URL is also printed as an ASCII QR code for scanning from a phone.
Run `src/requirements.py` once if the QR dependency is not installed yet.

When a recording is selected, the playback bar can pause the virtual camera
clock and browse the processed-frame history. The slider cannot move beyond the
newest frame that compute has processed. Play resumes the recording at the
newest frame, or replays cached history up to that frame first. Press `K` to
toggle play/pause, `J` to step backward one frame, and `L` to step forward one
frame. `J` and `L` pause playback; `L` at the newest frame processes exactly
one more source frame. Playback controls are not shown for the live camera.

The initial active lens is `src/lenses/main_menu.py`. The keyboard simulator
maps Up/Down or W/S to the single-axis joystick and Space/Enter to the button.
Left/Right and A/D are not controls. The SVG
must contain exactly `point-00` through `point-19`, each with `cx` and `cy`
attributes. Pressing the button in the main-menu lens announces the selected
point through the audio service.

## Tactile animations

Lenses can play a one-shot animation through their context. The animation is
rendered over the lens's current tactile frame and is sent to both the screen
preview and the physical grip:

```python
from interface.tactile_animation import RippleAnimation, WaveAnimation

self.context.play_tactile(RippleAnimation(origin="center-center"))
self.context.play_tactile(WaveAnimation(origin="bottom-right"))
```

Named origins use the nearest physical point from `grip.svg`, so they work
with the grip's irregular geometry. Starting another animation replaces the
current one; `context.controller.stop_tactile()` cancels it explicitly.

If `src/assets/audio/manifest.json` is present, the audio service preloads its
generated WAV clips through Qt Multimedia and plays exact phrase matches
immediately. Speech without a matching clip continues through the existing
runtime TTS backend.
