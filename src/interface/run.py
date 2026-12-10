"""Launch the developer screen UI.

Run from the repository root with ``begin.bat``.
"""

import argparse
from pathlib import Path
import sys

from compute.module.camera_feed import CameraFeed as PhysicalCameraFeed
from compute.module.virtual_feed import CameraFeed as VirtualCameraFeed
from compute.module.config import load_config
from compute.module.recorded_camera_feed import (
    CameraFeed, available_recordings, recording_by_name,
)
from compute.module.runtime import ComputeRuntime

from .lens_controller import LensController
from .settings_editor import SettingsLens
from .debug import configure_debug_log
from .tactile import (
    ChannelTactileOutput,
    CombinedHandInput,
    KeyboardHandInput,
    MirroredTactileOutput,
    ScreenTactileOutput,
)
from .ui import QApplication, ScreenShell
from .worker import ComputeWorker


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", action="store_true", help="use the physical stereo camera")
    source.add_argument("--recording", default="", help="recording filename or path")
    source.add_argument("--virtual", action="store_true", help="use the generated virtual room")
    parser.add_argument("--virtual-seed", type=int, default=None,
                        help="room seed in virtual mode")
    parser.add_argument("--tactile-port", default="COM4", help="serial port for the tactile grip")
    parser.add_argument("--tactile-interval", type=float, default=0.01,
                        help="seconds between tactile hardware updates")
    parser.add_argument("--lens", default="main_menu", help="the initial lens to load (default: main_menu)")
    parser.add_argument(
        "--depth-view",
        choices=("disparity", "point-cloud"),
        default="disparity",
        help="initial bottom-left view; tabs can switch views while running",
    )
    parser.add_argument("--debug-log", default="",
                        help="write detailed input/menu/speech diagnostics to this file")
    parser.add_argument("--screen-only", action="store_true",
                        help="disable the physical tactile grip")
    parser.add_argument(
        "--remote", action="store_true",
        help="serve one LAN-only browser view of the developer window",
    )
    parser.add_argument(
        "--remote-port", type=int, default=1022,
        help="TCP port for the LAN remote window (default: 1022)",
    )
    args = parser.parse_args(argv)

    if args.debug_log:
        configure_debug_log(args.debug_log)

    config = load_config()
    if args.virtual_seed is not None and not args.virtual:
        parser.error("--virtual-seed requires --virtual")
    if args.virtual_seed is not None:
        config.setdefault("virtual", {}).setdefault("scene", {})[
            "seed"
        ] = args.virtual_seed
    if args.recording:
        config["camera"]["recording"] = recording_by_name(args.recording)
    if not args.camera and not args.virtual and recording_by_name(config["camera"]["recording"]).stem.endswith("-flp"):
        config["camera"]["rotate_180"] = True
    from PySide6.QtWidgets import QApplication as QtApplication
    application = QtApplication(sys.argv)

    runtime = ComputeRuntime(config)
    feed_class = (VirtualCameraFeed if args.virtual else
                  PhysicalCameraFeed if args.camera else CameraFeed)
    recording_mode = not args.camera and not args.virtual
    feed_config = config if args.virtual else config["camera"]
    worker = ComputeWorker(runtime, feed_class, feed_config,
                           recording=recording_mode)
    screen_output = ScreenTactileOutput()
    if args.screen_only:
        hand_input = KeyboardHandInput()
        tactile_output = screen_output
    else:
        hardware_output = ChannelTactileOutput(
            port=args.tactile_port,
            interval_s=args.tactile_interval,
        )
        tactile_output = MirroredTactileOutput(screen_output, hardware_output)
        hand_input = CombinedHandInput(hardware_output)
    settings_path = Path(__file__).resolve().parents[1] / "compute" / "settings.json"
    from .settings import SettingsRegistry
    controller = LensController(
        tactile=tactile_output,
        settings=SettingsRegistry(settings_path),
        interface_config=config.get("interface", {}),
    )
    controller.register(SettingsLens)
    controller.discover_directory(Path(__file__).resolve().parents[1] / "lenses")
    initial_lens = args.lens if controller.has_lens(args.lens) else "main_menu"
    controller.start(initial_lens)

    def restart_recording(path):
        nonlocal runtime, worker
        worker.stop()
        runtime.finish()
        config["camera"]["recording"] = path
        config["camera"]["rotate_180"] = path.stem.endswith("-flp")
        controller.reset(initial_lens)
        runtime = ComputeRuntime(config)
        worker = ComputeWorker(runtime, feed_class, config["camera"],
                               recording=True)
        worker.start()
        return worker

    svg_path = Path(__file__).resolve().parents[1] / "assets" / "grip.svg"
    worker.start()
    window = ScreenShell(
        controller, worker, svg_path, hand_input,
        depth_view=args.depth_view, recording=recording_mode,
        virtual=args.virtual,
        virtual_pose=config.get("virtual", {}),
        recording_path=(
            recording_by_name(config["camera"].get("recording"))
            if recording_mode else None
        ),
        recording_options=available_recordings() if recording_mode else (),
        recording_changed=restart_recording if recording_mode else None,
        remote_port=args.remote_port if args.remote else None,
        remote_token=config.get("remote", {}).get("token"),
        remote_generate_token=config.get("remote", {}).get(
            "generate_token_on_start", True
        ),
    )
    window.show()
    application.aboutToQuit.connect(controller.close)
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
