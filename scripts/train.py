"""Thin wrapper for ``toddler-play train``."""

import sys

from toddler_play_recommender.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
