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
