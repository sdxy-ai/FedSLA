# FedSLA-XN targeted theory supplement

## 1. Update decomposition
For client \(i\), write the task-relevant spectral update as
\[
\Delta\Theta_i=\Delta\Theta_i^{\mathrm{shared}}+R_i,
\]
where the first term is uploaded and aggregated, while \(R_i\in\mathbb R^{K\times h}\) is a private order–channel residual. FedSLA-XN controls the two terms differently: a proximal objective stabilizes the shared term and a rank-\(r\) adapter approximates \(R_i\).

## 2. Shared-core drift bound
Let
\[
F_i(\Theta;\Theta_g)=f_i(\Theta)+\frac{\mu}{2}\|\Theta-\Theta_g\|_F^2.
\]
Assume \(\|\nabla f_i(\Theta)\|_F\le G_i\).

**Proposition 1 (inexact stationary drift bound).** If \(\widehat\Theta_i\) is \(\varepsilon_i\)-stationary for the local proximal objective,
\[
\|\nabla F_i(\widehat\Theta_i;\Theta_g)\|_F\le\varepsilon_i,
\]
then
\[
\|\widehat\Theta_i-\Theta_g\|_F\le\frac{G_i+\varepsilon_i}{\mu}.
\]

**Proof.** From
\[
\mu(\widehat\Theta_i-\Theta_g)=\nabla F_i(\widehat\Theta_i;\Theta_g)-\nabla f_i(\widehat\Theta_i),
\]
the triangle inequality gives the result. \(\square\)

For gradient descent with step size \(\eta\), fixed anchor \(\Theta_g\), initialization \(\Theta_i^0=\Theta_g\), and \(0<\eta\mu\le1\),
\[
\|\Theta_i^E-\Theta_g\|_F
\le \frac{G_i}{\mu}\left[1-(1-\eta\mu)^E\right]
\le \min\{\eta E G_i,G_i/\mu\}.
\]
This corollary explains why increasing local steps cannot make the idealized shared-core drift grow without bound when \(\mu>0\).

## 3. Rank-r residual approximation
Let the singular values of a full private spectral residual \(R_i\in\mathbb R^{K\times h}\) be \(\sigma_1\ge\cdots\ge\sigma_{\min(K,h)}\).

**Proposition 2 (best low-rank spectral residual).** The best rank-\(r\) approximation satisfies
\[
\min_{\operatorname{rank}(\widehat R)\le r}\|R_i-\widehat R\|_F^2
=\sum_{j>r}\sigma_j^2.
\]
This follows directly from the Eckart–Young–Mirsky theorem.

Let \(\mathcal P_i\) denote the linear Chebyshev propagation operator mapping an order–channel residual to its pre-activation output. Then
\[
\|\mathcal P_i(R_i)-\mathcal P_i(R_{i,r})\|_F
\le \|\mathcal P_i\|_{2\to F}\sqrt{\sum_{j>r}\sigma_j^2}.
\]
Thus rank-1 is justified when the first singular component dominates the task-relevant residual; the proposed rank ablation empirically tests this condition rather than assuming it universally.

## 4. What the theory does and does not claim
- It does not claim that Chebyshev orders are exactly orthogonal on every finite graph.
- It does not claim that all graph tasks are low-frequency dominated.
- It claims that the **private order–channel correction** may have low effective rank even when the original graph heterogeneity is high-dimensional.
- The drift theorem concerns the shared spectral core only; the private adapter is intentionally unconstrained by the proximal term.
