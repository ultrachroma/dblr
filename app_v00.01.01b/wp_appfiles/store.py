"""WP-06 app files: cache registry, preferences, logging, reset (spec 9).

Owned by WP-06 only. Implements app.contracts.appfiles.AppFiles. Depends on contracts only.
No image data in any JSON file. No install-folder or %LOCALAPPDATA% writes when DEBLUR_APP_DIR is set.
"""
import datetime as _dt
import json
import logging
import os
import re
from dataclasses import asdict
from logging.handlers import RotatingFileHandler
from typing import Any, Dict, List, Optional

from app.contracts import conventions as C
from app.contracts.appfiles import CacheEntry, Preferences
from app.contracts.errors import AppFilesError
from app.contracts.params import ExtParams, FaceDetectParams, GainParams

LOGGER_NAME = "deblur"
LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 5
_SCHEMA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "contracts", "schemas")
_log = logging.getLogger(LOGGER_NAME)


# --- helpers -----------------------------------------------------------------------------------
def resolve_app_dir() -> str:
    """DEBLUR_APP_DIR if set, else %LOCALAPPDATA%\\DeBlur (conventions.APP_DIR_ENV)."""
    env = os.environ.get(C.APP_DIR_ENV)
    if env:
        return os.path.abspath(env)
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, C.APP_NAME)


def utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _key(raw_path: str) -> str:
    # Case-insensitive on Windows (normcase lowercases there); identity on POSIX.
    return os.path.normcase(os.path.abspath(raw_path))


def _atomic_write_json(path: str, obj: Any) -> None:
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    part = path + C.PART_SUFFIX
    with open(part, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)  # atomic on the same volume; a leftover .part is never read


WINDOW_GEOMETRY_FILE = "window_geometry.json"  # W47/D5


# --- minimal JSON Schema checker (subset used by app/contracts/schemas) -------------------------


class SchemaError(ValueError):
    pass


_DATE_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _type_ok(inst: Any, t: str) -> bool:
    if t == "object":
        return isinstance(inst, dict)
    if t == "array":
        return isinstance(inst, list)
    if t == "string":
        return isinstance(inst, str)
    if t == "boolean":
        return isinstance(inst, bool)
    if t == "integer":
        return isinstance(inst, int) and not isinstance(inst, bool)
    if t == "number":
        return isinstance(inst, (int, float)) and not isinstance(inst, bool)
    raise SchemaError(f"unsupported type in schema: {t}")


def validate(inst: Any, schema: Dict[str, Any], where: str = "$") -> None:
    """Raise SchemaError if inst does not match schema (subset: const, type, required, properties,
    additionalProperties=false, items, minimum, maximum, exclusiveMinimum, pattern, format date-time)."""
    if "const" in schema and inst != schema["const"]:
        raise SchemaError(f"{where}: expected {schema['const']!r}")
    t = schema.get("type")
    if t is not None and not _type_ok(inst, t):
        raise SchemaError(f"{where}: expected {t}")
    if isinstance(inst, dict):
        for r in schema.get("required", []):
            if r not in inst:
                raise SchemaError(f"{where}: missing {r}")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extra = set(inst) - set(props)
            if extra:
                raise SchemaError(f"{where}: unexpected {sorted(extra)}")
        for k, v in inst.items():
            if k in props:
                validate(v, props[k], f"{where}.{k}")
    if isinstance(inst, list) and "items" in schema:
        for i, v in enumerate(inst):
            validate(v, schema["items"], f"{where}[{i}]")
    if isinstance(inst, (int, float)) and not isinstance(inst, bool):
        if "minimum" in schema and inst < schema["minimum"]:
            raise SchemaError(f"{where}: below minimum")
        if "maximum" in schema and inst > schema["maximum"]:
            raise SchemaError(f"{where}: above maximum")
        if "exclusiveMinimum" in schema and inst <= schema["exclusiveMinimum"]:
            raise SchemaError(f"{where}: not above exclusiveMinimum")
    if isinstance(inst, str):
        if "pattern" in schema and not re.search(schema["pattern"], inst):
            raise SchemaError(f"{where}: pattern mismatch")
        if schema.get("format") == "date-time" and not _DATE_TIME.match(inst):
            raise SchemaError(f"{where}: not an ISO 8601 UTC date-time")


def load_schema(name: str) -> Dict[str, Any]:
    with open(os.path.join(_SCHEMA_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def validate_against(schema_file: str, obj: Any) -> None:
    """Validate obj against app/contracts/schemas/<schema_file>. Raises SchemaError."""
    validate(obj, load_schema(schema_file))


# --- implementation ----------------------------------------------------------------------------
class AppFilesImpl:
    """Implements app.contracts.appfiles.AppFiles. Files live in app_dir()."""

    def __init__(self, app_dir: Optional[str] = None, log_max_bytes: int = LOG_MAX_BYTES):
        self._dir = os.path.abspath(app_dir) if app_dir else resolve_app_dir()
        self._log_max_bytes = log_max_bytes

    # paths
    def app_dir(self) -> str:
        os.makedirs(self._dir, exist_ok=True)
        return self._dir

    def _p(self, name: str) -> str:
        return os.path.join(self._dir, name)

    def _quarantine(self, path: str, reason: str) -> None:
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        dest = f"{path}.corrupt-{stamp}"
        os.replace(path, dest)
        _log.warning("corrupt file renamed to %s (%s); defaults used", dest, reason)

    # --- registry -----------------------------------------------------------------------------
    def _parse_registry(self, data: Any) -> List[CacheEntry]:
        validate_against("images_cache.schema.json", data)
        return [
            CacheEntry(
                raw_path=e["raw_path"],
                frame_dir=e["frame_dir"],
                processed_utc=e["processed_utc"],
                model_output_bytes=e["model_output_bytes"],
                missing=e["missing"],
            )
            for e in data["entries"]
        ]

    def _load_registry(self) -> List[CacheEntry]:
        path = self._p(C.IMAGES_CACHE_FILE)
        if not os.path.exists(path):
            return []
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return self._parse_registry(data)
        except (ValueError, SchemaError) as exc:
            self._quarantine(path, str(exc))
            return []

    def _save_registry(self, entries: List[CacheEntry]) -> None:
        data = {
            "schema": "deblur.images_cache",
            "schema_version": 1,
            "entries": [
                {
                    "raw_path": e.raw_path,
                    "frame_dir": e.frame_dir,
                    "processed_utc": e.processed_utc,
                    "model_output_bytes": int(e.model_output_bytes),
                    "missing": bool(e.missing),
                }
                for e in entries
            ],
        }
        try:
            validate_against("images_cache.schema.json", data)
        except SchemaError as exc:
            raise AppFilesError(f"registry entry invalid: {exc}") from exc
        os.makedirs(self._dir, exist_ok=True)
        _atomic_write_json(self._p(C.IMAGES_CACHE_FILE), data)

    def entries(self) -> List[CacheEntry]:
        return self._load_registry()

    def save_entries(self, entries: List[CacheEntry]) -> None:
        """Replace the whole registry (used by Clear all and tests). Atomic."""
        self._save_registry(list(entries))

    def upsert(self, entry: CacheEntry) -> None:
        entries = self._load_registry()
        k = _key(entry.raw_path)
        for i, e in enumerate(entries):
            if _key(e.raw_path) == k:
                entries[i] = entry
                break
        else:
            entries.append(entry)
        self._save_registry(entries)

    def remove(self, raw_path: str) -> None:
        k = _key(raw_path)
        entries = [e for e in self._load_registry() if _key(e.raw_path) != k]
        self._save_registry(entries)

    def scan(self) -> List[CacheEntry]:
        entries = self._load_registry()
        changed = False
        for e in entries:
            now_missing = not (os.path.isfile(e.raw_path) and os.path.isdir(e.frame_dir))
            if now_missing != e.missing:
                e.missing = now_missing
                changed = True
        if changed:
            self._save_registry(entries)
        return entries

    def total_registered_bytes(self) -> int:
        return sum(e.model_output_bytes for e in self._load_registry() if not e.missing)

    # --- preferences --------------------------------------------------------------------------
    @staticmethod
    def _prefs_to_dict(prefs: Preferences) -> Dict[str, Any]:
        return {
            "schema": "deblur.preferences",
            "schema_version": 1,
            "app_version": C.APP_VERSION,
            "default_params": asdict(prefs.default_params),
            "navigator_size_px": int(prefs.navigator_size_px),
            "overlay_colour": prefs.overlay_colour,
            "overlay_opacity": float(prefs.overlay_opacity),
            "overlay_visible": bool(prefs.overlay_visible),
            "show_navigator": bool(prefs.show_navigator),
            "show_inset": bool(prefs.show_inset),
            "show_full": bool(prefs.show_full),
            "link_pan_zoom": bool(prefs.link_pan_zoom),
        }

    @staticmethod
    def _check_invariants(p: GainParams) -> None:
        if not p.highlight_fade_start < p.highlight_fade_end:
            raise SchemaError("highlight fade start must be < end")
        if not p.shadow_fade_start < p.shadow_fade_end:
            raise SchemaError("shadow fade start must be < end")

    def _parse_prefs(self, data: Any) -> Preferences:
        validate_against("preferences.schema.json", data)
        dp = data["default_params"]
        params = GainParams(**{k: float(dp[k]) for k in dp})
        self._check_invariants(params)
        d = Preferences()
        return Preferences(
            default_params=params,
            navigator_size_px=int(data.get("navigator_size_px", d.navigator_size_px)),
            overlay_colour=data.get("overlay_colour", d.overlay_colour),
            overlay_opacity=float(data.get("overlay_opacity", d.overlay_opacity)),
            overlay_visible=bool(data.get("overlay_visible", d.overlay_visible)),
            show_navigator=bool(data.get("show_navigator", d.show_navigator)),
            show_inset=bool(data.get("show_inset", d.show_inset)),
            show_full=bool(data.get("show_full", d.show_full)),
            link_pan_zoom=bool(data.get("link_pan_zoom", d.link_pan_zoom)),
        )

    def load_preferences(self) -> Preferences:
        path = self._p(C.PREFERENCES_FILE)
        if not os.path.exists(path):
            return Preferences()
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return self._parse_prefs(data)
        except (ValueError, SchemaError) as exc:
            self._quarantine(path, str(exc))
            return Preferences()

    def save_preferences(self, prefs: Preferences) -> None:
        data = self._prefs_to_dict(prefs)
        try:
            validate_against("preferences.schema.json", data)
            self._check_invariants(prefs.default_params)
        except SchemaError as exc:
            raise AppFilesError(f"preferences invalid: {exc}") from exc
        os.makedirs(self._dir, exist_ok=True)
        _atomic_write_json(self._p(C.PREFERENCES_FILE), data)

    def reset_preferences(self) -> Preferences:
        # Touches ONLY preferences.json. Deliberately logs nothing (acceptance 5: log unchanged).
        defaults = Preferences()
        self.save_preferences(defaults)
        return defaults

    # --- ext preferences (W25; preferences.json is unchanged) --------------------------------------
    @staticmethod
    def _ext_to_dict(ext: ExtParams) -> Dict[str, Any]:
        f = ext.face_detect
        return {
            "schema": "deblur.preferences_ext",
            "schema_version": 1,
            "app_version": C.APP_VERSION,
            "bokeh_protect": float(ext.bokeh_protect),
            "show_bokeh": bool(ext.show_bokeh),
            "face_detect": {"min_score": float(f.min_score), "min_rel_size": float(f.min_rel_size),
                            "max_faces": int(f.max_faces)},
        }

    def load_ext_preferences(self) -> ExtParams:
        path = self._p(C.PREFERENCES_EXT_FILE)
        if not os.path.exists(path):
            return ExtParams()
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            validate_against("preferences_ext.schema.json", data)
            fd = data["face_detect"]
            return ExtParams(float(data["bokeh_protect"]), bool(data["show_bokeh"]),
                             FaceDetectParams(float(fd["min_score"]), float(fd["min_rel_size"]), int(fd["max_faces"])))
        except (ValueError, SchemaError) as exc:
            self._quarantine(path, str(exc))
            return ExtParams()

    def save_ext_preferences(self, ext: ExtParams) -> None:
        data = self._ext_to_dict(ext)
        try:
            validate_against("preferences_ext.schema.json", data)
        except SchemaError as exc:
            raise AppFilesError(f"ext preferences invalid: {exc}") from exc
        os.makedirs(self._dir, exist_ok=True)
        _atomic_write_json(self._p(C.PREFERENCES_EXT_FILE), data)

    def reset_ext_preferences(self) -> ExtParams:
        defaults = ExtParams()
        self.save_ext_preferences(defaults)
        return defaults

    # --- window geometry (W47/D5; separate file so preferences.json keys and schema stay unchanged) ---
    def load_window_geometry(self) -> Dict[str, Any]:
        path = self._p(WINDOW_GEOMETRY_FILE)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def save_window_geometry(self, data: Dict[str, Any]) -> None:
        os.makedirs(self._dir, exist_ok=True)
        _atomic_write_json(self._p(WINDOW_GEOMETRY_FILE), data)

    # --- logging ------------------------------------------------------------------------------
    def configure_logging(self, level: str = "INFO") -> str:
        os.makedirs(self._dir, exist_ok=True)
        path = self._p(C.LOG_FILE)
        logger = logging.getLogger(LOGGER_NAME)
        for h in list(logger.handlers):
            if getattr(h, "_deblur_app_handler", False):
                logger.removeHandler(h)
                h.close()
        handler = RotatingFileHandler(
            path, maxBytes=self._log_max_bytes, backupCount=LOG_BACKUP_COUNT, encoding="utf-8"
        )
        handler._deblur_app_handler = True  # type: ignore[attr-defined]
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        return path
