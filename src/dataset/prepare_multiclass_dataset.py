"""Prepare a balanced multiclass vehicle detection dataset."""

import sys

if __package__:
    from .balanced_dataset import MULTICLASS, main
else:
    from balanced_dataset import MULTICLASS, main


if __name__ == "__main__":
    sys.exit(main("multiclass", MULTICLASS))
