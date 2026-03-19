"""
Portfolio VaR Analysis - Main Entry Point
python main.py              # Full pipeline (fetch + compute + chart)
python main.py --no-fetch   # Use cached data
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from var_analysis import main
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Portfolio VaR Analysis")
    parser.add_argument("--no-fetch", action="store_true", help="Use cached CSV data")
    args = parser.parse_args()
    main(no_fetch=args.no_fetch)
