"""Prepare a balanced binary vehicle detection dataset."""

import sys

if __package__:
    from .balanced_dataset import BINARY, main
else:
    from balanced_dataset import BINARY, main


if __name__ == "__main__":
    sys.exit(main("binary", BINARY))
