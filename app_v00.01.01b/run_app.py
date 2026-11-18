"""DeBlur v00.01.01b entry point. Registers this folder as package `app`, then runs app.wp_integration.main.

Usage: python run_app.py [--check]
  --check  import the app package from this folder, print OK and its path, exit (no window).
"""
import importlib.util
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_deblur_bootstrap", _HERE / "_bootstrap.py")
_boot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_boot)
_boot.register_app_package()

from app.version import APP_VERSION  # noqa: E402

if __name__ == "__main__":
    if "--check" in sys.argv[1:]:
        import app.wp_integration.main as m  # noqa: E402
        print("OK", APP_VERSION, m.__file__)
        raise SystemExit(0)
    from app.wp_integration.main import main  # noqa: E402
    raise SystemExit(main(sys.argv))
