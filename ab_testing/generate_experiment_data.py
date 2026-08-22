"""
Simulates an A/B test comparing ticket resolution time WITHOUT retrieval
assistance (Control) vs. WITH access to similar past tickets (Treatment,
using the Week 2 retrieval module).

This is explicitly a SIMULATION, not live traffic — RetainIQ has no real
support team or users to run this on. The honest way to demonstrate
experimentation skill without live data is to state the simulation's
assumptions plainly (documented below) and then analyze the simulated data
with the same statistical rigor a real experiment would require. What's
being demonstrated is the analysis methodology (significance testing, power
analysis, effect size), not a claim that retrieval assistance definitely
speeds up real agents by this exact amount.

Simulation assumptions (deliberately realistic, not designed to guarantee
significance):
  - Control group: ticket resolution time ~ Lognormal, median ~25 min,
    reflecting the right-skewed nature of real support resolution times
    (most tickets resolve quickly, a few take much longer).
  - Treatment group: same distribution, but with a ~15% reduction in the
    underlying (log-scale) mean — the hypothesized effect of agents having
    relevant past tickets + resolutions in front of them.
  - Sample sizes and variance are set to realistic small-to-medium support
    team volumes, not inflated to force statistical significance.

Usage:
    python ab_testing/generate_experiment_data.py --n_per_group 300 --out data/processed/ab_test_data.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

# Simulation parameters — documented, not hidden.
CONTROL_MEDIAN_MINUTES = 25.0
TREATMENT_EFFECT = 0.15  # hypothesized 15% reduction in resolution time
LOG_SIGMA = 0.5  # controls the right-skew / spread of resolution times


def simulate_resolution_times(n_per_group, control_median=CONTROL_MEDIAN_MINUTES,
                                treatment_effect=TREATMENT_EFFECT, log_sigma=LOG_SIGMA, seed=42):
    """Core simulation logic, factored out so both the CLI script and the
    interactive Streamlit app use the exact same generation code — no risk
    of the two drifting apart. Returns (control_times, treatment_times) as
    numpy arrays."""
    rng = np.random.default_rng(seed)
    control_mu = np.log(control_median)
    treatment_mu = np.log(control_median * (1 - treatment_effect))
    control_times = rng.lognormal(mean=control_mu, sigma=log_sigma, size=n_per_group)
    treatment_times = rng.lognormal(mean=treatment_mu, sigma=log_sigma, size=n_per_group)
    return control_times, treatment_times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_per_group", type=int, default=300)
    parser.add_argument("--out", default="data/processed/ab_test_data.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    control_times, treatment_times = simulate_resolution_times(args.n_per_group, seed=args.seed)

    df = pd.concat([
        pd.DataFrame({"group": "control", "resolution_minutes": control_times}),
        pd.DataFrame({"group": "treatment", "resolution_minutes": treatment_times}),
    ], ignore_index=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"Simulated {args.n_per_group} tickets per group")
    print(f"  Control median resolution time:   {np.median(control_times):.2f} min")
    print(f"  Treatment median resolution time: {np.median(treatment_times):.2f} min")
    print(f"  (True underlying effect size: {TREATMENT_EFFECT:.0%} reduction — this is what")
    print(f"   the significance test in analyze_experiment.py should attempt to detect)")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
