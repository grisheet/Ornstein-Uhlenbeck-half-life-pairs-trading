"""Regenerate with python site/tests/fixture.py from the research environment."""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ou import fit_ou_ols, simulate_ou_exact

rng = np.random.default_rng(42)
path = simulate_ou_exact(0.05, 0.3, 0.02, 0.3, 251, rng=rng)[0]
f = fit_ou_ols(path)
data = dict(path=path.tolist(), z=np.random.default_rng(42).standard_normal(251).tolist(),
            expected=dict(theta=f.theta_daily, mu=f.mu, sigma=f.sigma_daily,
                          lo=f.theta_ci_low_daily, hi=f.theta_ci_high_daily,
                          hl=f.half_life, hlLo=f.half_life_ci_low, hlHi=f.half_life_ci_high,
                          ar=f.half_life_ar1))
Path(__file__).with_name("fixture.json").write_text(json.dumps(data, allow_nan=False) + "\n")
