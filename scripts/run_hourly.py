"""Run the hourly update locally (or from GitHub Actions).

Run from the project root:  python -m scripts.run_hourly
"""

from src.pipeline.hourly import run_hourly

if __name__ == "__main__":
    run_hourly()