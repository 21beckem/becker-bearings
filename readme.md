<img width="2100" height="500" alt="Becker Bearings Banner" src="https://github.com/user-attachments/assets/81b711af-b9a3-41ff-b1dc-b470f182b158" />

<br>

## Preview / Demo

### Recording of the UI when navigating an apartment
https://github.com/user-attachments/assets/27840e26-ea63-4e42-84a7-b43ef19d4b09

### Recording clip of me using it in a maze
https://github.com/user-attachments/assets/2ae2aad7-2e95-4caa-97c9-faba13684e87





## Instructions for Build and Use

Steps to build and/or run the software:

1. Run `activate.bat` to setup the environment and download everything

Instructions for using the software:

1. Run `begin.bat <arguments>`

Depending on what you're wanting to run, add these arguments:

| Argument | What it does |
| --- | --- |
| `--camera` | Use the physical stereo camera instead of a recorded camera feed. |
| `--recording <filename-or-path>` | Select a recording to use. Defaults to the recording configured in settings. |
| `--tactile-port <port>` | Serial port for the tactile grip. Default: `COM4`. |
| `--tactile-interval <seconds>` | Time between tactile hardware updates. Default: `0.01`. |
| `--lens <name>` | Choose the initial lens. Defaults to `main_menu`. |
| `--debug-log <file>` | Write detailed input, menu, and speech diagnostics to a file. |
| `--screen-only` | Disable the physical tactile grip and use keyboard hand input. |
| `--remote` | Serve one LAN-only browser view of the developer window. |
| `--remote-port <port>` | TCP port for the LAN remote window. Default: `1022`. |

### Recognition system

Recognition runs in the compute layer regardless of the active lens. It sends
only images selected for CREStereo processing to Gemini Live, then pairs the
returned boxes with that exact frame's CREStereo disparity, floor estimate, and
pose. Recognized objects persist as oriented rectangles in the 2D semantic map.

Copy `.env.example` to `.env.local`, then edit `.env.local` and add your Google
AI Studio key. The local file is ignored by Git and must not be committed:

```powershell
Copy-Item .env.example .env.local
# Edit .env.local so it contains: GEMINI_API_KEY=your-api-key
.\begin.bat
```

The default model, image interval, request timeout, semantic object limit,
removal-cone sampling, cone visibility (`show_cone`), and map-label text size
(`label_text_scale`) are configured in `src/compute/config.json`. Camera images
are sent while the compute system is running and recognition is enabled; local
depth and obstacle mapping continue if Gemini is unavailable. A process-level
`GEMINI_API_KEY` still takes precedence when one is set.

## Development Environment

To recreate the development environment, you need the following software and/or libraries with the specified versions:

* Python v3.13.14

## Future Work

The following items I plan to fix, improve, and/or add to this project in the future:

* [ ] Add IMU for better pose tracking
* [ ]
* [ ]
