"""PEP 621 console-script entrypoint shim delegating to ``bin/nexus``."""

from __future__ import annotations

from importlib.machinery import SourceFileLoader
import importlib.util
from pathlib import Path
from typing import Optional


def main(argv: Optional[list[str]] = None) -> int:
    """Load and invoke ``bin/nexus`` ``main(argv)`` cleanly."""
    bin_path = Path(__file__).resolve().parent.parent / "bin" / "nexus"
    loader = SourceFileLoader("nexus_cli_bin", str(bin_path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load nexus CLI script at {bin_path}")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return int(module.main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
