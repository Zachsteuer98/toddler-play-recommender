"""Thin wrapper for ``toddler-play recommend``."""

import sys

from toddler_play_recommender.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["recommend", *sys.argv[1:]]))
