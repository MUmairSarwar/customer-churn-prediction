"""Score a CSV using a trusted locally generated model; never send contacts."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from src.retention import score_batch, allocate, score_monitor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--model', type=Path, default=Path('models/retention.joblib'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--budget', type=float, default=500)
    args = p.parse_args()
    bundle = joblib.load(args.model)
    scores = score_batch(pd.read_csv(args.input), bundle)
    args.out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out / 'scores.csv', index=False)
    allocate(scores, budget=args.budget).to_csv(args.out / 'contact_plan.csv', index=False)
    report = score_monitor(bundle.reference_scores, scores.churn_probability)
    (args.out / 'monitoring.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
