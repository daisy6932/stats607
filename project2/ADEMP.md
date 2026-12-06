# ADEMP: reproducing Storey's independent normal simulation

The study reproduces Section 5, Table 2 and Figure 1.

## Sources and interpretation

Storey, J. D. (2002). *A direct approach to false discovery rates*. JRSS B 64(3), 479–498. [Paper](https://genomics.princeton.edu/storeylab/papers/directfdr.pdf), Sections 3–5, pp. 483–487; [author's errata](https://genomics.princeton.edu/storeylab/papers/directfdr_corrections.pdf), dated 2003-04-16. The published values are in `results/reference/table2.csv`.

Section 5 sets the fraction of nulls to pi0; the errata specify iid Bernoulli hypothesis labels for the theoretical model. The main analysis fixes the number of nulls. The sensitivity analysis draws null labels independently, following the errata. Section 5 does not specify the seed or how the BH cutoff was recorded.

## A — Aims

1. Reproduce the power patterns and numerical summaries in Table 2 for independent one-sided normal tests.
2. Measure bias and variability of the estimated null proportion and FDR, and quantify Monte Carlo uncertainty.
3. Evaluate whether the paper's same-data, estimated-level BH comparison supports a general claim of superiority. Report empirical FDR for BH as well as Storey's fixed region, and include conventional BH at a prespecified 0.05 as a contextual baseline.
4. Check the effect of random rather than fixed null counts, plus all-null and all-alternative sanity checks.

## D — Data-generating mechanisms

Each replicate contains `m=1000` independent statistics. Null statistics are `N(0,1)`; alternatives are `N(2,1)`. Compute one-sided `p=normal survival function(Z)`. The primary design has `m0=round(m*pi0)` nulls and `m1=m-m0` alternatives, in a fixed order (all methods are permutation invariant). The sensitivity design independently labels each test null with probability pi0. No estimated parameters from the generated sample enter p-value computation.

Use 1000 independent replicates per condition, as in Section 5, lambda=0.5, and gamma in {0.01,0.001}. The two gamma analyses share the same dataset within each pi0/mode/replicate to improve paired comparisons. Draws for distinct pi0/mode groups are independent. Seed 6072026; NumPy PCG64 via SeedSequence([seed, mode_code, round(1000*pi0), replicate]), where fixed=0 and iid=1. Each replicate is independently regenerable; reordering conditions or extending replication counts does not alter existing draws.

### Complete design matrix

All rows have m=1000, alternative mean=2, lambda=0.5, 1000 replicates. Each gamma cell below is a separate condition, so there are 40 conditions: 18 primary, 18 sensitivity, 4 boundary. Fixed/BH-at-estimated-level/BH-at-0.05 use the same data in each condition.

| pi0 | Fixed-count primary gamma | IID-label sensitivity gamma | Fixed-count boundary gamma |
|---|---|---|---|
| 0.0 | — | — | 0.01, 0.001 |
| 0.1 | 0.01, 0.001 | 0.01, 0.001 | — |
| 0.2 | 0.01, 0.001 | 0.01, 0.001 | — |
| 0.3 | 0.01, 0.001 | 0.01, 0.001 | — |
| 0.4 | 0.01, 0.001 | 0.01, 0.001 | — |
| 0.5 | 0.01, 0.001 | 0.01, 0.001 | — |
| 0.6 | 0.01, 0.001 | 0.01, 0.001 | — |
| 0.7 | 0.01, 0.001 | 0.01, 0.001 | — |
| 0.8 | 0.01, 0.001 | 0.01, 0.001 | — |
| 0.9 | 0.01, 0.001 | 0.01, 0.001 | — |
| 1.0 | — | — | 0.01, 0.001 |

The executable config is `config/study.json`; analysis exports one explicit row per condition to `results/design_matrix.csv`. A separate small `config/smoke.json` is for pipeline checks only.

## E — Estimands / targets

The target null proportion is $`\pi_0`$. Fixed-region power has the analytic value

```math
b(\gamma)=\overline{\Phi}\!\left(\Phi^{-1}(1-\gamma)-2\right).
```

Here $`V`$ is the number of false rejections and $`R`$ is the number of rejections:

```math
\mathrm{FDR}=\mathbb{E}\!\left[\frac{V}{\max(R,1)}\right],
\qquad
\mathrm{pFDR}=\mathbb{E}\!\left[\frac{V}{R}\,\middle|\,R>0\right].
```

With fixed counts $`m_0`$ and $`m_1=m-m_0`$, the exact FDR is

```math
\mathrm{FDR}(\gamma)=m_0\gamma\int_0^1
(1-\gamma+\gamma t)^{m_0-1}(1-b(\gamma)+b(\gamma)t)^{m_1}\,dt.
```

It is zero when $`m_0=0`$. The probability of any rejection is
$`1-(1-\gamma)^{m_0}(1-b(\gamma))^{m_1}`$, and pFDR is FDR divided by that probability.

For iid labels, let $`q=\pi_0\gamma+(1-\pi_0)b(\gamma)`$. Then

```math
\mathrm{pFDR}(\gamma)=\frac{\pi_0\gamma}{q},
\qquad
\mathrm{FDR}(\gamma)=\frac{\pi_0\gamma}{q}\left[1-(1-q)^m\right].
```

These analytic targets provide checks on the simulation.

## M — Methods

**Storey fixed region:** reject p-values at or below $`\gamma`$. Let
$`W=\#\{i:p_i>\lambda\}`$ and $`R=\#\{i:p_i\le\gamma\}`$. Retain the raw
null-fraction estimate for diagnostics; the estimator uses the capped value:

```math
\widehat{\pi}_{0,\mathrm{raw}}=\frac{W}{m(1-\lambda)},
\qquad
\widehat{\pi}_0=\min\left(1,\widehat{\pi}_{0,\mathrm{raw}}\right).
```

The FDR and pFDR estimates are

```math
\widehat{\mathrm{FDR}}=\min\left(1,\frac{\widehat{\pi}_0m\gamma}{\max(R,1)}\right),
\qquad
\widehat{\mathrm{pFDR}}=\min\left(1,
\frac{\widehat{\pi}_0m\gamma}{\max(R,1)[1-(1-\gamma)^m]}\right).
```

**BH at estimated level (paper comparison):** use the Storey FDR estimate
from the same replicate as $`\alpha`$. For ordered p-values, select

```math
k=\max\{i:p_{(i)}\le\alpha i/m\},
```

and reject through rank $`k`$. An empty qualifying set gives no rejections.
Record the largest rejected observed p-value as the cutoff, or zero when
nothing is rejected. The paper does not specify its cutoff convention.

**BH at fixed 0.05 (extension):** apply the same step-up rule with
$`\alpha=0.05`$ as a comparison with the replicate-specific levels.

## P — Performance measures and reporting

The analysis averages replicate-level power and FDP, with pFDR calculated among replicates with at least one rejection. Monte Carlo standard errors use the sample standard deviation divided by the square root of the valid replicate count. Pointwise 95% intervals use the mean ± 1.96 MCSE. Power differences use paired replicates. Estimator bias and RMSE use the analytic targets.

The power figure overlays published Table 2 values. The diagnostics show bias in the estimated null fraction and FDR. Two additional figures show empirical FDR and iid-minus-fixed power differences. The latter use independent-stream MCSEs, computed as the square root of the sum of the two mean variances.
