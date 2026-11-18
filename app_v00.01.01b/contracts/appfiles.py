"""WP-06 app-level files contract: cache registry, preferences, logging, reset (spec 9).

Location: os.environ[DEBLUR_APP_DIR] if set (tests MUST set it), else %LOCALAPPDATA%\\DeBlur. Never the install
folder, no admin rights. Files: images_cache.json (schemas/images_cache.schema.json), preferences.json
(schemas/preferences.schema.json), deblur.log. All JSON writes atomic (.part + os.replace). No image data in either JSON.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Protocol, runtime_checkable

from .params import ExtParams, GainParams


@dataclass
class CacheEntry:
    """One processed frame. model_output_bytes: size registered at commit / after clear (0 after clear).
    missing: set by scan() when the RAW or the frame folder no longer exists (skipped and flagged, spec 9)."""
    raw_path: str
    frame_dir: str
    processed_utc: str
    model_output_bytes: int
    missing: bool = False


@dataclass
class Preferences:
    """App-wide defaults (spec 9). overlay_colour: '#RRGGBB'. overlay_opacity: 0..1."""
    default_params: GainParams = field(default_factory=GainParams)
    navigator_size_px: int = 512
    overlay_colour: str = "#FF3B30"
    overlay_opacity: float = 0.35
    overlay_visible: bool = True
    show_navigator: bool = True
    show_inset: bool = True
    show_full: bool = True
    link_pan_zoom: bool = True


@runtime_checkable
class AppFiles(Protocol):

    def app_dir(self) -> str:
        """Create (if needed) and return the app folder."""
        ...

    # --- registry ---------------------------------------------------------------------------
    def entries(self) -> List[CacheEntry]:
        """All registry entries (missing ones flagged, not removed)."""
        ...

    def upsert(self, entry: CacheEntry) -> None:
        """Insert or replace by raw_path (case-insensitive on Windows)."""
        ...

    def remove(self, raw_path: str) -> None: ...

    def scan(self) -> List[CacheEntry]:
        """Re-check existence of every RAW and frame folder; update `missing`; return entries."""
        ...

    def total_registered_bytes(self) -> int:
        """Sum of model_output_bytes over non-missing entries (shown as 'space freed' estimate before Clear all)."""
        ...

    # --- preferences -------------------------------------------------------------------------
    def load_preferences(self) -> Preferences:
        """Corrupt or missing file -> defaults (and the corrupt file is renamed *.corrupt-<utc>; logged)."""
        ...

    def save_preferences(self, prefs: Preferences) -> None: ...

    def reset_preferences(self) -> Preferences:
        """Write defaults; touches ONLY preferences.json (spec 9). Returns the defaults."""
        ...

    # --- logging -----------------------------------------------------------------------------
    def configure_logging(self, level: str = "INFO") -> str:
        """Configure the root 'deblur' logger to write <app_dir>/deblur.log (rotating, 5 x 5 MB). Returns the log path.
        Never logs secrets; logs paths, stage timings, errors."""
        ...


@runtime_checkable
class AppExtFiles(Protocol):
    """v00.01.01b addition (W25): app-level ExtParams defaults in <app_dir>/preferences_ext.json (schema
    deblur.preferences_ext v1). preferences.json is NOT changed. Implemented by wp_appfiles.AppFilesImpl."""

    def load_ext_preferences(self) -> ExtParams:
        """Missing or corrupt file -> ExtParams() factory defaults (bokeh_protect 0.75); a corrupt file is renamed
        *.corrupt-<utc> like preferences.json."""
        ...

    def save_ext_preferences(self, ext: ExtParams) -> None: ...

    def reset_ext_preferences(self) -> ExtParams:
        """Write ExtParams() defaults; touches ONLY preferences_ext.json."""
        ...
