"""
Analyzes the simulated A/B test with proper statistical rigor: Welch's
t-test (does not assume equal variance between groups — safer default than
Student's t-test for real-world data), Cohen's d effect size, a bootstrap
confidence interval on the difference in means (robust to the resolution
time distribution's right-skew), and a power analysis answering "how many
samples would be needed to reliably detect an effect this size?"

Usage:
    python ab_testing/analyze_experiment.py --data data/processed/ab_test_data.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats


def cohens_d(a, b):
    n_a, n_b = len(a), len(b)
    pooled_std = np.sqrt(((n_a - 1) * np.var(a, ddof=1) + (n_b - 1) * np.var(b, ddof=1)) / (n_a + n_b - 2))
    return (np.mean(a) - np.mean(b)) / pooled_std


def bootstrap_ci_diff_means(a, b, n_boot=10000, ci=0.95, seed=42):
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        a_sample = rng.choice(a, size=len(a), replace=True)
        b_sample = rng.choice(b, size=len(b), replace=True)
        diffs[i] = np.mean(a_sample) - np.mean(b_sample)
    lower = np.percentile(diffs, (1 - ci) / 2 * 100)
    upper = np.percentile(diffs, (1 + ci) / 2 * 100)
    return lower, upper


def required_sample_size(effect_size_d, alpha=0.05, power=0.80):
    """Closed-form approximation for two-sample t-test sample size per
    group, given a target Cohen's d, using the normal approximation
    (accurate enough for n > ~20 per group, which covers realistic support
    team volumes)."""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_power = stats.norm.ppf(power)
    n = 2 * ((z_alpha + z_power) / effect_size_d) ** 2
    return int(np.ceil(n))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/ab_test_data.csv")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    control = df[df["group"] == "control"]["resolution_minutes"].values
    treatment = df[df["group"] == "treatment"]["resolution_minutes"].values

    print(f"Control:   n={len(control)}, mean={np.mean(control):.2f} min, median={np.median(control):.2f} min")
    print(f"Treatment: n={len(treatment)}, mean={np.mean(treatment):.2f} min, median={np.median(treatment):.2f} min")

    # Welch's t-test — does not assume equal variances between groups.
    t_stat, p_value = stats.ttest_ind(control, treatment, equal_var=False)
    print(f"\n=== Welch's t-test ===")
    print(f"  t-statistic: {t_stat:.4f}")
    print(f"  p-value:     {p_value:.6f}")
    if p_value < args.alpha:
        print(f"  Result: statistically significant at alpha={args.alpha} "
              f"(reject null hypothesis of no difference)")
    else:
        print(f"  Result: NOT statistically significant at alpha={args.alpha} "
              f"(cannot reject null hypothesis)")

    # Effect size
    d = cohens_d(control, treatment)
    print(f"\n=== Effect size ===")
    print(f"  Cohen's d: {d:.4f} ({'small' if abs(d) < 0.5 else 'medium' if abs(d) < 0.8 else 'large'} effect)")

    # Bootstrap CI — robust to the right-skewed distribution, doesn't rely
    # on the t-test's normality assumptions.
    ci_low, ci_high = bootstrap_ci_diff_means(control, treatment)
    print(f"\n=== Bootstrap 95% CI on mean difference (control - treatment) ===")
    print(f"  [{ci_low:.2f}, {ci_high:.2f}] minutes")
    if ci_low > 0:
        print(f"  Interval excludes 0 -> consistent with treatment being faster")
    else:
        print(f"  Interval includes 0 -> effect not conclusively different from zero")

    # Power analysis — how many samples would be needed for a smaller,
    # harder-to-detect effect (e.g. half the size observed here)?
    smaller_effect = abs(d) / 2
    n_needed = required_sample_size(smaller_effect)
    print(f"\n=== Power analysis ===")
    print(f"  Observed effect size (Cohen's d): {abs(d):.3f}")
    print(f"  Sample size actually used: {len(control)} per group")
    print(f"  If the true effect were half this size (d={smaller_effect:.3f}),")
    print(f"  detecting it reliably (power=0.80, alpha=0.05) would need "
          f"~{n_needed} tickets per group")


if __name__ == "__main__":
    main()