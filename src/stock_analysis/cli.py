import argparse
import sys
import runpy
from pathlib import Path

def main(argv=None):
    parser = argparse.ArgumentParser(description="Run stock market analysis pipeline")
    parser.add_argument("--script", type=str, default=str(Path(__file__).resolve().parents[2] / "scripts" / "stock_market_analysis.py"),
                        help="Path to the analysis script (default: scripts/stock_market_analysis.py)")
    parser.add_argument("--data-dir", type=str, default=str(Path(__file__).resolve().parents[2] / "data"),
                        help="Path to data directory")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args(argv)

    # Expose DATA_DIR to the executed script if it wants it
    import os
    os.environ.setdefault("DATA_DIR", args.data_dir)

    if args.verbose:
        print(f"[stock-analysis] Running: {args.script}")
        print(f"[stock-analysis] DATA_DIR={os.environ['DATA_DIR']}")

    # Execute the target script in its own namespace (like running it directly)
    runpy.run_path(args.script, run_name="__main__")

if __name__ == "__main__":
    main()
