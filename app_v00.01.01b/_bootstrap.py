"""Register THIS folder as the top-level package `app`.

The folder name app_v00.01.01b contains dots, so it is not an importable package name.
The code inside imports `app.<wp_x>`; without this bootstrap `import app` would resolve to
the v1 package `<worktree>\app` (or the main checkout's app) instead of this copy.

Call register_app_package() BEFORE any `import app...`.
"""
import importlib.util
import pathlib
import sys

PKG = "app"
HERE = pathlib.Path(__file__).resolve().parent


def register_app_package():
    existing = sys.modules.get(PKG)
    if existing is not None:
        if pathlib.Path(existing.__file__).resolve().parent == HERE:
            return existing
        raise RuntimeError(
            f"package 'app' already loaded from {existing.__file__}; "
            "register_app_package() must run before any other 'app' import"
        )
    spec = importlib.util.spec_from_file_location(
        PKG, HERE / "__init__.py", submodule_search_locations=[str(HERE)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[PKG] = module
    spec.loader.exec_module(module)
    return module
