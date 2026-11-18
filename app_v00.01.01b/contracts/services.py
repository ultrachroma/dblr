"""Service bundle handed to the UI (WP-10). WP-10 tests build it from fakes; WP-11 builds it from real implementations.
The UI owns its own controller/state machine; it talks to the rest of the app ONLY through these protocols."""
from dataclasses import dataclass

from .appfiles import AppFiles
from .core import GainLibrary
from .deps import DependencyManager
from .export import Exporter, RawInspector
from .frames import FrameStore
from .history import PatchHistory
from .mask import MaskEngine
from .region import RegionRenderer
from .worker import ModelWorker


@dataclass
class AppServices:
    gain: GainLibrary
    region: RegionRenderer
    mask: MaskEngine
    history: PatchHistory
    frames: FrameStore
    appfiles: AppFiles
    worker: ModelWorker
    deps: DependencyManager
    raw: RawInspector
    exporter: Exporter
