"""Sensitivity check: refit elongation_index (paper 6-cell model) with
target_accept=0.95 to confirm the 21 divergences at 0.9 don't shift the HDI.
Writes only to paper_ctrl_bmp4/check_elongation_index_ta095.txt and its trace."""
import arviz as az
import numpy as np
import export_bayesian_stats_paper as m


def main():
    m.SAMPLER["target_accept"] = 0.95
    raw = m.load_all()
    trace, n_obs, handling = m.fit_gamma(raw, "elongation_index")
    az.to_netcdf(trace, m.OUT_DIR / "trace_elongation_index_ta095.nc")
    s = az.summary(trace, var_names=["cond_effect"], hdi_prob=0.94).iloc[0]
    vals = trace.posterior["cond_effect"].values.ravel()
    line = (f"elongation_index target_accept=0.95 n={n_obs}: effect={s['mean']:+.4f} "
            f"94% HDI=[{s['hdi_3%']:.4f}, {s['hdi_97%']:.4f}] "
            f"ratio={np.exp(vals).mean():.3f} [{np.exp(s['hdi_3%']):.3f}, {np.exp(s['hdi_97%']):.3f}] "
            f"P(<0)={(vals < 0).mean():.3f} r_hat={s['r_hat']:.3f} ess={s['ess_bulk']:.0f} "
            f"div={int(trace.sample_stats['diverging'].sum())}")
    print(line, flush=True)
    (m.OUT_DIR / "check_elongation_index_ta095.txt").write_text(line + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
