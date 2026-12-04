# Becker Bearings
*Navigation for the blind*

<br>

## Instructions for Build and Use

Steps to build and/or run the software:

1. Run `activate.bat` to setup the environment and download everything

Instructions for using the software:

Run `begin.bat <arguments>`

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

## Development Environment

To recreate the development environment, you need the following software and/or libraries with the specified versions:

* Python v3.13.14

## Future Work

The following items I plan to fix, improve, and/or add to this project in the future:

* [ ] Add IMU for better pose tracking
* [ ] 
* [ ] 