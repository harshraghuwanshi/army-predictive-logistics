"""Rebuild everything from scratch: data -> cleaning -> models -> metrics.

Usage:  python run_pipeline.py [--quick]
--quick uses 50 trees instead of 200 (about 4x faster, slightly lower accuracy).
"""
import sys
import time

from src import generate_data, models, preprocess

quick = "--quick" in sys.argv
t0 = time.time()
print("1/3  Generating synthetic data ...")
generate_data.generate_all()
print("2/3  Validating and cleaning ...")
preprocess.run()
print("3/3  Training and evaluating models ...")
models.run(n_estimators=50 if quick else 200)
print(f"\nDone in {time.time() - t0:.0f} s. Start the dashboard with:  streamlit run app/Home.py")
