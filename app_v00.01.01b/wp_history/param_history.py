"""V0101B-W31 param history core (S9): ordered param states, restore, named snapshots, JSON sidecar.

Pure logic. Params are plain dicts of JSON-serialisable values (no contract types imported).
Mask edits are NOT stored here (they stay on the existing undo/redo). Restore appends; nothing is removed.
"""
import copy
import json
import os
import tempfile
from datetime import datetime, timezone

SCHEMA = "deblur.param_history"
VERSION = 1
HISTORY_CAP = 200  # non-snapshot entries; snapshots are never dropped
DEBOUNCE_S = 2.0


class Entry:
    __slots__ = ("label", "params", "utc", "snapshot")

    def __init__(self, label, params, utc=None, snapshot=None):
        self.label = str(label)
        self.params = copy.deepcopy(dict(params))
        self.utc = utc or datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.snapshot = snapshot

    def to_dict(self):
        return {"label": self.label, "params": copy.deepcopy(self.params),
                "utc": self.utc, "snapshot": self.snapshot}


class ParamHistory:
    def __init__(self, cap=HISTORY_CAP, save_fn=None, debounce_s=DEBOUNCE_S):
        self._cap = int(cap)
        self._save_fn = save_fn
        self._debounce_s = float(debounce_s)
        self.entries = []
        self._dirty = False
        self._last_save = None

    # ----- recording
    def record(self, label, params):
        """Append a step unless identical to the last entry. Returns True if appended."""
        if self.entries and self.entries[-1].params == dict(params):
            return False
        self.entries.append(Entry(label, params))
        self._dirty = True
        self._enforce_cap()
        return True

    def restore(self, index):
        """Return a copy of entry[index].params and append a 'Restored: <label>' step."""
        src = self.entries[index]  # IndexError if out of range
        params = copy.deepcopy(src.params)
        self.entries.append(Entry(f"Restored: {src.label}", params))
        self._dirty = True
        self._enforce_cap()
        return params

    def snapshot(self, name, params):
        name = str(name).strip()
        if not name:
            raise ValueError("snapshot name must not be empty")
        self.entries.append(Entry(name, params, snapshot=name))
        self._dirty = True
        return True

    def _enforce_cap(self):
        non_snap = [i for i, e in enumerate(self.entries) if e.snapshot is None]
        excess = len(non_snap) - self._cap
        if excess > 0:
            drop = set(non_snap[:excess])
            self.entries = [e for i, e in enumerate(self.entries) if i not in drop]

    # ----- persistence
    def to_dict(self):
        return {"schema": SCHEMA, "version": VERSION,
                "entries": [e.to_dict() for e in self.entries]}

    @property
    def dirty(self):
        return self._dirty

    def flush(self):
        """Save now if dirty (call on close / before reopen); ignores the debounce. Returns True if saved."""
        if self._save_fn is None or not self._dirty:
            return False
        self._save_fn(self.to_dict())
        self._dirty = False
        return True

    def maybe_save(self, now):
        """Debounced save via the injected save_fn. Returns True if a save happened."""
        if self._save_fn is None or not self._dirty:
            return False
        if self._last_save is not None and (now - self._last_save) < self._debounce_s:
            return False
        self._save_fn(self.to_dict())
        self._dirty = False
        self._last_save = now
        return True


def _valid_entry(d):
    return (isinstance(d, dict) and isinstance(d.get("label"), str)
            and isinstance(d.get("params"), dict) and isinstance(d.get("utc"), str)
            and (d.get("snapshot") is None or isinstance(d.get("snapshot"), str)))


def from_dict(data, cap=HISTORY_CAP):
    """Tolerant load: any structural problem -> empty history (never raises)."""
    h = ParamHistory(cap=cap)
    try:
        # The W25 sidecar store writes/validates "schema_version"; our own to_dict also writes "version". Accept either.
        ver = data.get("schema_version", data.get("version")) if isinstance(data, dict) else None
        if not isinstance(data, dict) or data.get("schema") != SCHEMA or type(ver) is not int or ver != VERSION:
            return h
        raw = data.get("entries")
        if not isinstance(raw, list) or not all(_valid_entry(d) for d in raw):
            return h
        h.entries = [Entry(d["label"], d["params"], utc=d["utc"], snapshot=d["snapshot"]) for d in raw]
        h._enforce_cap()
    except Exception:
        return ParamHistory(cap=cap)
    return h


def load_history_file(path, cap=HISTORY_CAP):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return from_dict(json.load(f), cap=cap)
    except (OSError, ValueError):
        return ParamHistory(cap=cap)


def write_history_file(path, history):
    """Atomic write (temp file + replace)."""
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".param_history.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(history.to_dict(), f, indent=1)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _pretty(key):
    s = str(key).replace("_", " ")
    return s[:1].upper() + s[1:]


def _fmt(v):
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def labels(old, new):
    """'Detail scale 48 -> 60' style text from two param dicts."""
    parts = []
    for k in sorted(set(old) | set(new)):
        a, b = old.get(k, "-"), new.get(k, "-")
        if a != b:
            parts.append(f"{_pretty(k)} {_fmt(a)} -> {_fmt(b)}")
    return ", ".join(parts) if parts else "No change"
