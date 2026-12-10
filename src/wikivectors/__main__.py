"""Lets `python -m wikivectors ...` run the command line tool, same as `wikivectors ...`."""

import sys

from .cli import main

sys.exit(main())
