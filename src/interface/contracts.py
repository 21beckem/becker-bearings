"""Stable contracts shared by lenses, the screen shell, and hardware adapters."""

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from time import monotonic


class TactileState(IntEnum):
    OFF = 0
    LOW = 1
    HIGH = 2


@dataclass(frozen=True)
class TactileFrame:
    """Exactly one state for each of the twenty tactile points."""

    points: tuple[TactileState, ...]

    def __post_init__(self):
        if len(self.points) != 20:
            raise ValueError("A tactile frame must contain exactly 20 points")
        normalized = tuple(TactileState(point) for point in self.points)
        object.__setattr__(self, "points", normalized)

    @classmethod
    def off(cls):
        return cls((TactileState.OFF,) * 20)


@dataclass(frozen=True)
class HandInputState:
    joystick: float = 0.0
    button_down: bool = False
    button_pressed: bool = False
    timestamp_s: float = field(default_factory=monotonic)

    def __post_init__(self):
        if not -1.0 <= self.joystick <= 1.0:
            raise ValueError("joystick must be between -1 and 1")


class SpeechCategory(str, Enum):
    """The reason a message is spoken, used by the quiet-mode policy."""

    CONTENT = "content"
    CONTEXT = "context"
    OPTION = "option"
    VALUE = "value"
    CHANGE = "change"
    CONFIRMATION = "confirmation"
    ERROR = "error"
    INSTRUCTION = "instruction"


class SpeechMessageType(str, Enum):
    """Queue policy for one complete spoken message."""

    LENS_ENTRY = "LensEntry"
    MENU_OPTION = "MenuOption"
    INSTRUCTION = "Instruction"
    ERROR = "Error"


@dataclass(frozen=True)
class SpeechPart:
    """One contiguous audio segment inside a composite spoken message."""

    text: str
    clip_id: str = ""
    # When false, missing generated audio is not replaced with runtime TTS.
    allow_tts: bool = True


@dataclass(frozen=True)
class SpeechRequest:
    text: str
    category: SpeechCategory = SpeechCategory.CONTENT
    clip_id: str = ""
    message_id: str = ""
    message_type: SpeechMessageType | None = None
    lens_id: str = ""
    error_key: str = ""
    play_after_instructions: bool = False
    audio_parts: tuple[SpeechPart, ...] = ()
    blocks_tactile: bool = False


@dataclass(frozen=True)
class LensOutput:
    tactile: TactileFrame = field(default_factory=TactileFrame.off)
    header_text: str = ""
    info_title: str = ""
    info_lines: tuple[str, ...] = ()
    view_mode: str = "map"
    speech: tuple[SpeechRequest, ...] = ()
    view_payload: object = None
    # Logical menu navigators represented by this output.  The controller
    # composes these into the shared four-column tactile menu layout.
    menu_layers: tuple = ()


@dataclass(frozen=True)
class SettingSpec:
    key: str
    label: str
    value_type: str
    default: object
    description: str = ""
    choices: tuple[object, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    choice_labels: tuple[str, ...] = ()
    label_audio_key: str = ""


@dataclass(frozen=True)
class LensManifest:
    lens_id: str
    name: str
    description: str
    settings: tuple[SettingSpec, ...] = ()
    # Screen-only presentation options for the grip preview. These do not
    # change point numbering or the frame sent to the physical grip.
    grip_rotation: int = 0
    grip_flip_horizontal: bool = False
    grip_flip_vertical: bool = False

    def __post_init__(self):
        if self.grip_rotation not in (0, 90, 180, 270):
            raise ValueError("grip_rotation must be one of 0, 90, 180, or 270")
        if not isinstance(self.grip_flip_horizontal, bool):
            raise TypeError("grip_flip_horizontal must be a bool")
        if not isinstance(self.grip_flip_vertical, bool):
            raise TypeError("grip_flip_vertical must be a bool")


class Lens:
    """Base class for a modular lens."""

    manifest = LensManifest("unnamed", "Unnamed lens", "No description")

    def start(self, context):
        pass

    def validate_settings(self, values):
        """Return an error message for invalid lens settings, or ``None``."""
        return None

    def update(self, snapshot, input_state):
        return LensOutput()

    def handle_view_click(self, snapshot, x_fraction, y_fraction):
        """Handle a click in the lens view, if that lens supports one."""
        return None

    def handle_view_key(self, snapshot, key):
        """Handle a keyboard direction in the lens view, if supported."""
        return None

    def destroy(self):
        pass
