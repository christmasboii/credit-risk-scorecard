"""Run the full pipeline end to end."""
import sys
import time

from src import challenger, exports, features, load, scorecard, strategy

STEPS = [("load", load), ("features", features), ("scorecard", scorecard),
         ("challenger", challenger), ("strategy", strategy), ("exports", exports)]

if __name__ == "__main__":
    skip_load = "--skip-load" in sys.argv
    for name, mod in STEPS:
        if skip_load and name in ("load", "features"):
            continue
        t = time.time()
        print(f"\n=== {name} ===")
        mod.main()
        print(f"[{name}] {time.time() - t:.0f}s")
