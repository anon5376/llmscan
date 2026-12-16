"""PyInstaller entry script: everything is in llmscan.app.frozen so it can be tested from source."""

import sys

from llmscan.app.frozen import main

if __name__ == "__main__":
    sys.exit(main())
