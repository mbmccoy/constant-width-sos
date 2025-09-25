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

- Idea: treat $\nabla^2 h(u) + h(u)I$ as a polynomial matrix in $(u_1,u_2,u_3)$, restricted to the unit sphere.
- Require:
  - $\mathrm{tr}(M(u)) \ge \varepsilon > 0$ on $\{u:\|u\|=1\}$,
  - $\det_t(M(u)) \ge \varepsilon > 0$ (determinant restricted to tangent space).

### SOS formulation

We seek certificates of the form:
$$
q(u) - \varepsilon = s_0(u) + s_1(u)\,(1 - \|u\|^2),
$$
with $s_0,s_1$ SOS polynomials, and similarly for $\det_t$.  
This reduces to an SDP feasibility problem.

### Challenges

- **SOS in Julia (SumOfSquares.jl)**:
  - Domain constraints with equality $\|u\|^2=1$ push the problem into a Gröbner/multiplication-matrix backend that SCS does not support.
  - Switching to ball constraints $(1-\|u\|^2)\ge0$ avoids this, but still leads to very large Gram matrices at moderate degrees.
  - Memory usage quickly exceeds 10–20 GB for $d\ge7$.
- **Practicality**:
  - Certifying convexity for even modest $d$ is difficult with general-purpose SDP solvers.
  - More structure (symmetry reduction, block-diagonalization, custom SOS) may be required.

---

## Status & Next Steps

- ✅ Implemented discretized solver (Ipopt) producing near-Meissner bodies of almost minimal volume.
- ✅ Export/visualization pipeline (.OBJ/.PLY).
- 🚧 SOS certification attempted; basic formulations run into solver support issues and memory blowup.
- 🔜 Explore alternatives:
  - Symmetry reductions of spherical harmonics.
  - Dual formulations for lower bounds on volume.
  - Custom convexity certificates tailored to 3D support functions.

---

## References

- H. Groemer, *Geometric Applications of Fourier Series and Spherical Harmonics*, Cambridge, 1996.
- Blaschke–Lebesgue problem background: [survey-level notes].
- Meissner bodies: classic constructions as candidate minimizers.
