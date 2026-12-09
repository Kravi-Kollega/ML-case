"""Predict one archive label per input row, using a local trusted model file."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", "-i", type=Path, required=True)
    parser.add_argument("--output-path", "-o", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=ROOT / "analysis/archive_model.joblib")
    args = parser.parse_args()

    artifact = joblib.load(args.model_path)
    features = artifact["features"]
    records = pd.read_csv(args.input_path, usecols=["id", *features])
    X = records[features].to_numpy(dtype=float)
    if not len(X):
        args.output_path.write_text("")
        return
    with threadpool_limits(limits=1):
        probabilities = np.zeros((len(X), len(artifact["classes"])))
        for name, model in artifact["models"].items():
            probabilities += artifact["weights"][name] * model.predict_proba(X)
    if artifact["bias"] is not None:
        probabilities = np.log(np.clip(probabilities, 1e-12, 1)) + artifact["bias"]
    labels = artifact["classes"][probabilities.argmax(axis=1)]
    pd.Series(labels).to_csv(args.output_path, index=False, header=False)


if __name__ == "__main__":
    main()
