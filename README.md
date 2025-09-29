# Minimal Volume Convex Body of Constant Width (3D)

## Problem Statement

We are interested in the **Blaschke–Lebesgue problem** in three dimensions:

> Among all convex bodies in $\mathbb{R}^3$ of constant width $w$, which has the minimal volume?

For normalization we set $w = 1$.  
In two dimensions the minimizer is known to be the Reuleaux triangle, but in 3D the minimizer is conjectured (but not proved) to be a *Meissner body* (a modification of the Reuleaux tetrahedron).

---

### Support function formulation

A convex body $K \subset \mathbb{R}^3$ can be represented by its **support function**
$$
h(u) = \max_{x \in K} \langle x, u \rangle, \quad u \in \mathbb{S}^2.
$$

- The **constant width constraint** is
  $$
  h(u) + h(-u) = 1, \quad \forall u \in \mathbb{S}^2,
  $$
  which is linear in the coefficients of $h$.

- The **volume** can be expressed in terms of $h$ and its derivatives:
  $$
  \mathrm{Vol}(K) = \tfrac{1}{3} \int_{\mathbb{S}^2} h(u) \, \det\!\big(\nabla^2 h(u) + h(u) I\big) \, d\sigma(u).
  $$

- **Convexity condition**: $h$ is the support function of a convex body iff
  $$
  \nabla^2 h(u) + h(u) I \succeq 0 \quad \forall u \in \mathbb{S}^2.
  $$

---

## Current Approach: Discretized Optimization

The Julia **prototype** in [constant_width_3d.jl](constant_width_3d.jl) does the following:

* Represents the support function as a polynomial on the sphere

  $$
    h(u)=\tfrac12 + g(u),\qquad 
    g(u)=\sum_{\text{odd } \ell\in\{3,5,\dots,d\}}\ \sum_{i+j+k=\ell} c_{ijk}\,x^i y^j z^k\Big|_{x,y,z=u}
  $$

  (we exclude degree 1 to kill translations; constant width follows because $g$ is odd).
* Enforces **convexity** at a nearly uniform set of sphere points using the correct tangential operator

  $$
  \mathcal A(u)=\nabla^2_{S}h(u)+h(u)\, I
  \;\;\equiv\;\;
  M(u)=P(u)\,\nabla^2 F(u)\,P(u)+\big(F(u)-u\!\cdot\!\nabla F(u)\big)\,P(u),
  $$

  where $F$ is the ambient polynomial, $P(u)=I-uu^\top$, and $M$ is a $3\times3$ matrix with the tangent-plane eigenvalues of $\mathcal A$.
  We impose at each node $u_k$:

  * **trace** $ \operatorname{tr}M(u_k)\ge \varepsilon$,
  * **determinant** $ \tfrac12\!\big((\operatorname{tr}M)^2-\operatorname{tr}(M^2)\big)(u_k)\ge \varepsilon$.
* Adds a simple **SO(3) gauge** on degree-3: set two degree-3 coefficients to zero and require another to be nonnegative (picks a canonical orientation, without imposing any extra symmetry).
* Minimizes the **volume** functional

  $$
  V=\frac{\pi}{6}+\frac12\!\int_{S^2}\! g^2\,d\sigma\;-\;\frac14\!\int_{S^2}\!\|\nabla_S g\|^2\,d\sigma,
  $$

  computed **exactly** via closed-form sphere-moment formulas (no quadrature).

This is a **nonlinear program** (concave quadratic objective; nonlinear poly constraints from the determinant). It’s a solid exploration tool; later we can swap the discrete convexity checks for a full SOS certificate if you want a proof-style relaxation.

### Future work: Spherical harmonic expansion

Another approach to the problem, which may be useful, is to expand $h$ in **spherical harmonics** up to degree $d$:
$$
h(u) = \tfrac{1}{2} + \sum_{i=1}^N c_i Y_i(u),
$$
with $N$ the number of harmonics of degree $\leq d$. The constant term is pinned to $1/2$ so that the width condition is automatically satisfied (only odd harmonics remain free).

- **Decision variables**: coefficients $c_i$.
- **Objective**: volume $V(c)$ (concave in $c$ for $d$ fixed).
- **Constraints**:
  - Constant width: linear, already enforced by choice of basis.
  - Convexity: $\nabla^2 h(u) + h(u) I \succeq 0$.  
    *Currently enforced by discretizing $\mathbb{S}^2$ with a grid of points $\{u_j\}$.*

Thus we solve a nonlinear program:
$$
\begin{aligned}
\text{minimize } & V(c) \\
\text{subject to } & \nabla^2 h(u_j) + h(u_j) I \succeq 0, \quad j=1,\dots,M.
\end{aligned}
$$

### Results so far

- With $d \approx 13$ and $M \approx 200$ grid points, we obtain bodies whose volumes are extremely close to the Meissner value:
  $$
  V^* \approx 0.4270 \quad \text{vs.} \quad V_\text{Meissner} \approx 0.41986.
  $$
- The numerically optimized shapes visibly resemble Meissner bodies.
- Some non-convexity remains at corners/spindle regions when the grid is coarse or tolerances are loose.

This strongly validates the implementation as a heuristic solver.

---

## Work in Progress: Sum-of-Squares Certification

To move from **heuristic evidence** toward a **computational proof**, we want to certify convexity conditions *globally*, not just on a grid.

- Idea: treat  the spherical Hessian $\nabla^2 h(u) + h(u)I$ as a polynomial matrix in $(u_1,u_2,u_3)$, restricted to the unit sphere. Verify that the Hessian is non-negative on the tangents to the sphere using SOS formulation.

---

## Variables and “manifold”

* Indeterminates: $u=(u_1,u_2,u_3)$, $v=(v_1,v_2,v_3)$ (commuting).
* Tangent-bundle manifold (all **equalities**):
  $$
  g_1(u):=1-|u|^2=0,\qquad g_2(u,v):=u^\top v=0,\qquad g_3(v):=1-|v|^2=0.
  $$
  This encodes “$u\in\mathbb S^2$, $v\in T_u\mathbb S^2$ with $|v|=1$”.

---

## Support function parameterization (constant width)

* Fix a support degree $d_h\in\mathbb N$.

* Basis for $h$:
  $$
  \mathcal B_h={b_1(u),\dots,b_N(u)}=\big\{1\big\}\cup{\text{all odd-degree monomials in }u \text{ of degree }\le d_h}.
  $$

* Coefficients $c=(c_1,\dots,c_N)^\top$ and support function
  $$
  h(u)=\sum_{k=1}^N c_k,b_k(u),\qquad\text{with the linear constraint }c_1=\tfrac12\quad(\text{width }=1).
  $$
  (Even monomials are excluded by construction.)

* Projection target $c_{\rm target}\in\mathbb R^N$ (same basis, with its first entry set to $1/2$).

---

## The spherical convexity operator and scalarization

Let $P(u)=I-uu^\top$ (projector onto $T_u\mathbb S^2$). For any polynomial $f(u)$, let $\nabla f$ and $\nabla^2 f$ be the ambient gradient/Hessian.

* Define the (rank-2) symmetric operator
  $$
  M(u)\ :=\ P(u)\,\nabla^2 h(u)\,P(u)\ +\ \big(h(u)-u^\top\nabla h(u)\big)\,P(u).
  $$
  It satisfies $M(u)u=0$ and equals $\nabla^2_S h + h,I_{T_u}$ on the sphere.

* Precompute the **basis blocks** once, for each $b_k$:
  $$
  M_k(u)\ :=\ P\,\nabla^2 b_k\,P\ +\ \big(b_k - u^\top\nabla b_k\big)\,P,
  \qquad M(u)=\sum_{k=1}^N c_k\,M_k(u).
  $$

* Scalarize on the tangent bundle:
  $$
  p(u,v)\ :=\ v^\top M(u)\,v\ =\ \sum_{k=1}^N c_k\,\phi_k(u,v),\qquad
  \phi_k(u,v):=v^\top M_k(u)\,v.
  $$

_Note_: In the code, it is important to ensure that the polynomial $p(u,v)$ is _quadratic_ in $v$.

### Degree bookkeeping

If $\deg b_k=d$, then:

* $\deg\big(P,\nabla^2 b_k,P\big)\le (d-2)+2+2=d\!+\!2$,
* $\deg\big((b_k-u\!\cdot\!\nabla b_k)P\big)\le d+2$,
* so $\deg M_k\le d+2$,
* and $\deg \phi_k=\deg(v^\top M_k v)\le (d+2)+2=d+4$.
  Hence
  $$
  \boxed{\deg p\ \le\ d_h+4.}
  $$

---

## SOS certificate on a **pure equality** variety

We use **one** SOS and **free** (unconstrained) multipliers on the equalities:

* Pick monomial vectors
  $$
  z(u,v)\in\mathbb R^{n_z}\ \text{(all monomials in $(u,v)$ of degree }\le d_{\rm sos}),
  $$
  $$
  w(u,v)\in\mathbb R^{n_w}\ \text{(all monomials in $(u,v)$ of degree }\le d_\lambda).
  $$

* Decision variables:
  $$
  Q\succeq 0\ \ (\text{Gram matrix}),\qquad \alpha_1,\alpha_2,\alpha_3\in\mathbb R^{n_w}.
  $$
  Define $\sigma_0(u,v)=z(u,v)^\top Q\,z(u,v)$ and $\lambda_i(u,v)=\alpha_i^\top w(u,v)$.

* **Certificate identity** (global polynomial identity, not just on $\mathcal C$):
  $$
  \boxed{\quad p(u,v)\ =\ \sigma_0(u,v)\ +\ \lambda_1(u,v)\,g_1(u)\ +\ \lambda_2(u,v)\,g_2(u,v)\ +\ \lambda_3(u,v)\,g_3(v).\quad}
  $$
  Evaluated on the manifold $\mathcal C$ (where $g_i=0$), this enforces $p|_{\mathcal C}=\sigma_0|_{\mathcal C}\ge 0$.

---

## Coefficient matching (linear equalities)

Choose a **coefficient basis** $\mathcal B={m_\ell(u,v)}*{\ell=1}^L$ of all monomials in $(u,v)$ of total degree up to
$$
\boxed{\quad D\ \ge\ \max\big\{\,\deg p,\ 2d*{\rm sos},\ d_\lambda+\deg g_{\max},(=d_\lambda+2)\,\big\}. \quad}
$$
**This bound is crucial.** With $d_h=5$ and $d_{\rm sos}=3,d_\lambda=2$, you need $D\ge \max{9,6,4}=9$.
Picking (D) too small (e.g. $D=d_h+1=6$) under-constrains the identity and can make the projection appear “trivial.”

Let $\mathrm{coef}_{\mathcal B}[\cdot]\in\mathbb R^L$ be the coefficient vector map. Then there exist fixed linear maps:

* $P\in\mathbb R^{L\times N}$ s.t.
  $$
  \mathrm{coef}_{\mathcal B}[p]=P,c
  \quad\text{since }p=\sum c_k,\phi_k;
  $$
* a Gram map $\mathcal G:\mathbb S^{n_z}\to\mathbb R^L$ s.t.
  $$
  \mathrm{coef}_{\mathcal B}[\sigma_0]=\mathcal G(Q);
  $$
* and $L_1,L_2,L_3\in\mathbb R^{L\times n_w}$ s.t.
  $$
  \mathrm{coef}_{\mathcal B}[\lambda_i g_i]=L_i,\alpha_i.
  $$

The certificate becomes the **linear system**
$$
\boxed{\quad P,c\ =\ \mathcal G(Q)\ +\ L_1,\alpha_1\ +\ L_2,\alpha_2\ +\ L_3,\alpha_3. \quad}
$$

---

## The convex projection program

Minimize squared distance to the target $c_{\rm target}$ subject to the SOS identity:
$$
\begin{aligned}
\min_{c,Q,\alpha_1,\alpha_2,\alpha_3}\quad & |c-c_{\rm target}|*2^2 \
\text{s.t.}\quad
& c_1=\tfrac12,\
& P,c\ =\ \mathcal G(Q)\ +\ L_1,\alpha_1\ +\ L_2,\alpha_2\ +\ L_3,\alpha_3,\
& Q\succeq 0\qquad(\text{all other vars free}).
\end{aligned}
$$
Everything is **affine** except $Q\succeq 0$ (a convex cone), so this is an SDP.

---

## Optional but useful gauges

* Degree-1 (linear) terms correspond to translations. If you want a unique representative, add
  $\sum_{\deg(b_k)=1} c_k^2$ to the objective or set those $c_k=0$.

---

With the equations above, you should be able to check each line of your code:

* `support_basis(deg_h)` ↔ $\mathcal B_h$ and the indexing of $c$.
* `spherical_operator_M(h)` ↔ $M(u)$.
* building `phi_k` implicitly via `p = v' M v` with `h = Σ c_k b_k`.
* `z` and `w` ↔ monomial vectors of degrees $d_{\rm sos}$ and $d_\lambda$.
* one PSD Gram $Q$ (for $\sigma_0$); $\lambda_i$ built as free polynomials.
* **Coefficient matching** on a basis of degree $D$ per the bound above.

---

## Status & Next Steps

- ✅ Implemented discretized solver (Ipopt) producing near-Meissner bodies of almost minimal volume.
- ✅ Export/visualization pipeline (.OBJ/.PLY).
- 🚧 SOS certification attempted; still not working.

---

## References

- H. Groemer, *Geometric Applications of Fourier Series and Spherical Harmonics*, Cambridge, 1996.
- Blaschke–Lebesgue problem background: [survey-level notes].
- Meissner bodies: classic constructions as candidate minimizers.
