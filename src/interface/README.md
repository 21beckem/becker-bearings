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

The remote token is configured in `src/compute/config.json` under `remote`.
Set `generate_token_on_start` to `false` to reuse the configured `token` on
every start; leave it `true` to generate a new four-digit token each time.

When a recording is selected, the playback bar can pause the virtual camera
clock and browse the processed-frame history. The slider cannot move beyond the
newest frame that compute has processed. Play resumes the recording at the
newest frame, or replays cached history up to that frame first. Press `K` to
toggle play/pause, `J` to step backward one frame, and `L` to step forward one
frame. `J` and `L` pause playback; `L` at the newest frame processes exactly
one more source frame. Playback controls are not shown for the live camera.
The recording dropdown in the same bar restarts the complete session with a
different bundled recording. It is not shown for the live camera.

The initial active lens is `src/lenses/main_menu.py`. The keyboard simulator
maps Up/Down to the single-axis joystick and Space/Enter to the button. In the
best-guess navigator lens, WASD moves the manual destination on the map.
Left/Right and A/D are not controls. The SVG
must contain exactly `point-00` through `point-19`, each with `cx` and `cy`
attributes. Pressing the button in the main-menu lens announces the selected
point through the audio service.

Lens manifests may orient the developer-screen grip preview independently of
the tactile frame sent to hardware. Use `grip_rotation=0`, `90`, `180`, or
`270`, plus `grip_flip_horizontal=True` and/or `grip_flip_vertical=True` when
the visual grip needs a different orientation:

```python
manifest = LensManifest(
    "example", "Example", "An example lens.",
    grip_rotation=90,
    grip_flip_horizontal=True,
)
```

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
