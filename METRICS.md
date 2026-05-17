# Metrics for Spectral Memory Geometry

## Activation covariance

For hidden states \(H\in\mathbb R^{N\times d}\):

\[
C = \frac{1}{N-1}(H-\bar H)^\top(H-\bar H).
\]

## Spectral gap

For descending eigenvalues \(\lambda_1\geq\cdots\geq\lambda_d\):

\[
\gamma_r(C)=\lambda_r-\lambda_{r+1}.
\]

When \(r=d\), the package uses \(\gamma_r=\lambda_r\).

## Explained variance ratio

\[
\operatorname{EVR}_r(C)=\frac{\sum_{i=1}^r\lambda_i}{\sum_i\lambda_i+\epsilon}.
\]

## Subspace overlap

Let \(U\in\mathbb R^{d\times r}\) and \(V\in\mathbb R^{d\times s}\) be orthonormal bases.

\[
\operatorname{overlap}(U,V)=\|U^\top V\|_F^2/\min(r,s).
\]

Zero means orthogonal subspaces. One means complete overlap.

## Subspace drift

\[
d(U_t,U_0)=\|U_tU_t^\top-U_0U_0^\top\|_F.
\]

## Orthogonality error

For adapter up-projection \(B\):

\[
\epsilon_B=\|B^\top B-I\|_F.
\]

## Cross-residue proxy

Given memory basis \(U_m\) and retain basis \(U_r\):

\[
\rho_{m,r}=\|U_m^\top U_r\|_2.
\]

This is a representation-level proxy for Fisher cross-residue.

## Relearning work proxy

For a sequence of parameter updates \(\Delta\theta_t\):

\[
W = \sum_t \|\Delta\theta_t\|_2^2.
\]

A future version should replace Euclidean norm with an empirical Fisher norm:

\[
W_G = \sum_t \Delta\theta_t^\top G_\theta \Delta\theta_t.
\]

