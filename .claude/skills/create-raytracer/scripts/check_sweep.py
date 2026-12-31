"""Run the SDK's 2.5D checks, including every returned hop."""
import sys

from pytrazers.check import main

if __name__ == "__main__":
    sys.argv.extend(["--case", "sweep"])
    sys.exit(main())
