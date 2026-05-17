# SPEC: Memory Writing as Controlled Geometric Deformation

## 1. Core claim

Memory writing is the deliberate creation of a stable deformation in the geometry of future inference and future learning.

Let a model be represented by parameters \(\theta\), conditional distribution \(p_\theta(y\mid x)\), hidden states \(h_\ell(x)\), and induced statistical geometry \(G_\theta\). A memory write maps

\[
\theta \mapsto \theta' = \theta + \Delta\theta_m
\]

and induces geometric changes

\[
\Delta_m = (\Delta G_m, \Delta C_m, \Delta \nabla_m, \Delta R_m, \ldots).
\]

The implementation target is the tractable activation-level proxy

\[
C_m = \operatorname{Cov}_{x\in\mathcal D_m}[h_\ell(x)],
\]

with a stable memory subspace \(U_m\) identified by a spectral gap.

## 2. Spectral-gap mechanism

A memory is treated as stable when an operator \(C_m\), \(G_m\), \(H_m\), or graph Laplacian \(L_m\) has a separated memory-bearing eigenspace.

For activation covariance:

\[
\gamma_m = \lambda_r(C_m) - \lambda_{r+1}(C_m).
\]

The rank-\(r\) subspace

\[
S_m = \operatorname{span}(u_1,\ldots,u_r)
\]

is a memory carrier when:

1. retrieval accuracy is high;
2. \(\gamma_m\) is positive and robust;
3. overlap with unrelated/retain subspaces is controlled;
4. future training does not rapidly collapse \(\gamma_m\);
5. targeted damping of \(S_m\) selectively removes the memory.

## 3. Adapter mechanism

Insert a low-rank adapter at a hidden state:

\[
h' = h + s B \sigma(Ah),
\]

where:

\[
A\in\mathbb R^{r\times d},\qquad B\in\mathbb R^{d\times r}.
\]

The memory adapter creates a low-rank deformation:

\[
\Delta h = s B \sigma(Ah).
\]

A spectral write objective is:

\[
\mathcal L =
\mathcal L_{\text{recall}}
+ \lambda_{\text{retain}}\mathcal L_{\text{retain}}
+ \lambda_{\text{orth}}\|B^\top B-I\|_F^2
+ \lambda_{\text{gap}}\mathcal L_{\text{gap}}
+ \lambda_{\text{cross}}\mathcal L_{\text{cross}}.
\]

Where:

- \(\mathcal L_{\text{recall}}\): writes memory facts;
- \(\mathcal L_{\text{retain}}\): preserves base behavior;
- \(\mathcal L_{\text{orth}}\): keeps memory channels clean;
- \(\mathcal L_{\text{gap}}\): opens a spectral gap;
- \(\mathcal L_{\text{cross}}\): controls interference with retain/background modes.

## 4. Engineering requirements

A compliant implementation must expose:

1. adapter insertion point;
2. rank and scale controls;
3. activation capture for memory and retain data;
4. spectral telemetry;
5. gap regularization hooks;
6. subspace overlap and drift metrics;
7. targeted memory-subspace damping for forgetting experiments;
8. reproducible synthetic test harness.

## 5. Acceptance criteria

The first-stage hypothesis is supported if, compared to an ordinary low-rank adapter, the spectrally regularized adapter achieves:

1. comparable or better memory recall;
2. comparable retain accuracy;
3. larger activation memory gap;
4. lower memory-retain subspace overlap;
5. slower forgetting under unrelated follow-up training;
6. cleaner targeted forgetting when memory subspace is damped;
7. higher relearning work after true gap collapse than after mere output suppression.

## 6. Falsification criteria

The mechanism is weakened if:

1. spectral gap does not correlate with recall robustness;
2. gap regularization improves spectra but not behavior;
3. high-gap memories interfere more with retain behavior;
4. targeted subspace damping removes retain behavior as strongly as memory behavior;
5. relearning work does not distinguish gap closure from output suppression.

## 7. MODULUS framing

The low-rank adapter is a controlled deformation operator. Spectral telemetry estimates whether this deformation has become a stable, localized residue in the geometry of future inference. The memory write is successful when the induced deformation is retrievable, isolated, stable, and auditable.

