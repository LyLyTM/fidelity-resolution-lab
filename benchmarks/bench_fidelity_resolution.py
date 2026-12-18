"""Benchmark tables for fidelity-resolution-lab.  Run: python3 benchmarks/bench_fidelity_resolution.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fidelity_resolution_lab.core import (adaptive_lambda_mse, advantage_mse,
                                          crossover_rho,
                                          gradient_crossover_rho,
                                          gradient_mse, optimal_lambda,
                                          outcome_mse, overfit_critic,
                                          sigma_e_from_rho)

RHOS = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
LAMS = [0.0, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0]


def table(title, header, rows):
    print(f"\n## {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")


def main():
    print(f"outcome-level MSE (no critic) = {outcome_mse():.1f}  "
          f"[H=64, sigma_c=1, sigma_eps=2, sigma_v=3]")

    table("1. Advantage MSE by fidelity rho x GAE lambda (iid critic error)",
          ["rho", "sigma_e"] + [f"lam={l}" for l in LAMS],
          [[r, f"{sigma_e_from_rho(r, 3.0):.2f}"]
           + [f"{advantage_mse(l, r):.2f}" for l in LAMS] for r in RHOS])

    rows = []
    for r in RHOS:
        lam, mse = optimal_lambda(r)
        rows.append([r, f"{lam:.2f}", f"{mse:.2f}",
                     f"{mse / outcome_mse():.3f}",
                     f"{advantage_mse(0.0, r) / outcome_mse():.3f}"])
    table("2. Optimal lambda*(rho): coarser credit as fidelity drops",
          ["rho", "lambda*", "MSE*", "MSE*/outcome", "MSE(lam=0)/outcome"],
          rows)

    table("3. Crossover fidelity rho* vs outcome credit, by lambda",
          ["lambda"] + [str(l) for l in LAMS],
          [["rho*"] + [f"{crossover_rho(l):.3f}" for l in LAMS]])

    rows = []
    for label, kw in [("iid", dict(structure="iid")),
                      ("AR(1) phi=0.5", dict(structure="ar1", phi=0.5)),
                      ("AR(1) phi=0.9", dict(structure="ar1", phi=0.9)),
                      ("AR(1) phi=0.99", dict(structure="ar1", phi=0.99)),
                      ("constant", dict(structure="constant"))]:
        rows.append([label] + [f"{advantage_mse(l, 0.8, **kw):.2f}"
                               for l in (0.0, 0.5, 0.9)])
    table("4. Within-trajectory error structure at rho=0.8 "
          "(temporal persistence helps differencing)",
          ["structure", "lam=0", "lam=0.5", "lam=0.9"], rows)

    rows = []
    for st in ("random", "persistent", "cluster"):
        rows.append([st] + [f"{gradient_crossover_rho(l, st, reps=400):.3f}"
                            for l in (0.0, 0.5, 0.85)])
    table("5. Batch-gradient crossover rho* by error structure across "
          "episodes (N=64, score_share=0.05)",
          ["structure", "lam=0", "lam=0.5", "lam=0.85"], rows)

    rows = []
    for psi in (0.0, 0.02, 0.05, 0.1, 0.25):
        rows.append([psi] + [f"{gradient_crossover_rho(0.0, st, score_share=psi, reps=400):.3f}"
                             for st in ("random", "persistent", "cluster")])
    table("6. Persistence penalty needs shared score direction "
          "(lam=0 crossover rho* vs score_share)",
          ["score_share", "random", "persistent", "cluster"], rows)

    rows = []
    for n in (8, 64, 512):
        rows.append([n] + [f"{gradient_crossover_rho(0.0, st, n_batch=n, reps=400):.3f}"
                           for st in ("random", "persistent")])
    table("7. Bigger batch raises the persistent-error bar, not the random one",
          ["batch N", "random rho*", "persistent rho*"], rows)

    rows = []
    for h in (8, 16, 64, 256):
        lam, mse = optimal_lambda(0.8, h=h)
        rows.append([h, f"{outcome_mse(h=h):.0f}",
                     f"{crossover_rho(0.0, h=h):.3f}", f"{lam:.2f}",
                     f"{mse / outcome_mse(h=h):.3f}"])
    table("8. Horizon H (sigma_v scales as 0.375*sqrt(H))",
          ["H", "outcome MSE", "crossover rho* (lam=0)", "lambda* @rho=0.8",
           "MSE*/outcome"], rows)

    rows = []
    for gamma in (0.9, 0.95, 0.99, 1.0):
        rows.append([gamma] + [f"{advantage_mse(l, 0.8, gamma=gamma):.2f}"
                               for l in (0.0, 0.5, 0.85)]
                    + [f"{optimal_lambda(0.8, gamma=gamma)[0]:.2f}"])
    table("9. Discount gamma at rho=0.8 (gamma acts like extra coarsening "
          "of the critic term, lambda* compensates upward)",
          ["gamma", "lam=0", "lam=0.5", "lam=0.85", "lambda*"], rows)

    profile = np.linspace(0.95, 0.4, 64)
    adapt, uniform, lam_t = adaptive_lambda_mse(profile)
    table("10. Heterogeneous fidelity (rho 0.95 -> 0.4 along trajectory)",
          ["estimator", "MSE"],
          [["uniform lambda (best)", f"{uniform:.2f}"],
           ["adaptive lambda_t", f"{adapt:.2f}"],
           ["lambda_t at t=0/16/32/48",
            "/".join(f"{lam_t[t]:.2f}" for t in (0, 16, 32, 48))]])

    rows = []
    for kappa in (0.3, 0.5, 0.8):
        r = overfit_critic(kappa)
        rows.append([kappa, f"{r['in_sample_apparent_sigma_e']:.2f}",
                     f"{r['fresh_apparent_sigma_e']:.2f}",
                     f"{r['in_sample_lam0_mse']:.2f}",
                     f"{r['fresh_lam0_mse']:.2f}"])
    table("11. Overfit critic (memorised fraction kappa of training returns)",
          ["kappa", "apparent sigma_e in-sample", "fresh",
           "lam=0 MSE in-sample", "fresh"], rows)

    rows = []
    for rho_true in (0.5, 0.8):
        lam_oracle, mse_oracle = optimal_lambda(rho_true)
        for rho_hat in (0.5, 0.8, 0.95):
            lam_hat, _ = optimal_lambda(rho_hat)
            mse = advantage_mse(lam_hat, rho_true)
            rows.append([rho_true, rho_hat, f"{lam_hat:.2f}", f"{mse:.2f}",
                         f"{mse / mse_oracle:.3f}"])
    table("12. Misestimated fidelity: lambda chosen for rho_hat, "
          "applied at rho_true (cost vs oracle lambda)",
          ["rho_true", "rho_hat", "lambda chosen", "MSE", "MSE/oracle"],
          rows)

    print("\ngradient MSE check (lam=0, rho=0.8):",
          {st: round(gradient_mse(0.0, 0.8, st, reps=400), 5)
           for st in ("random", "persistent", "cluster", "outcome")})


if __name__ == "__main__":
    main()
