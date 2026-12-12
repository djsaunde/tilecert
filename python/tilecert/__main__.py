"""Allow running `python3 -m tilecert`."""

from tilecert.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
