using JuMP
using DynamicPolynomials
using LinearAlgebra
using SCS
using JuMP, SumOfSquares, COSMO

const MOI = JuMP.MOI

# 1) Indeterminates and bases
@polyvar u1 u2 u3 v1 v2 v3
u = [u1, u2, u3];
v = [v1, v2, v3];

# Constraints polynomials for the manifold:
g1 = 1 - (u1^2 + u2^2 + u3^2)   # 1 - u·u
g2 = u1 * v1 + u2 * v2 + u3 * v3     #  u·v
g3 = 1 - (v1^2 + v2^2 + v3^2)   # 1 - v·v

# Choose SOS degree d for multipliers:
d = 3
z = monomials([u1, u2, u3, v1, v2, v3], 0:d)   # vector z(u,v)
B = monomials([u1, u2, u3, v1, v2, v3], 0:2d+2)  # coefficient basis big enough

# 2) Decision variables parametrize a symmetric polynomial matrix M(u) affine in c
#    Example: M(u) = sum_k c_k * Mk(u) ; here we just demonstrate with a simple template
#    Build p(u,v) = v' M(u) v = sum_k c_k * (v' Mk(u) v)
templates = [
    [u1 0 0; 0 0 0; 0 0 0],            # Mk(u) examples (polynomial entries)
    [0 u2 0; u2 0 0; 0 0 0],
    [0 0 u3; 0 0 0; u3 0 0]
]
K = length(templates)
# make them symmetric explicitly
templates = [0.5 * (T + transpose(T)) for T in templates]

function vT_Mk_v(T)
    # T is 3x3 polynomial matrix in u
    s = zero(u1)
    for i in 1:3, j in 1:3
        s += v[i] * T[i, j] * v[j]
    end
    return s
end

phi = [vT_Mk_v(T) for T in templates]  # each is a polynomial in (u,v)
#model = Model(() -> COSMO.Optimizer())  # ADMM

model = Model(() -> SCS.Optimizer())
#set_silent(model)

@variable(model, c[1:K])   # your decision variables (affine in p)
p = sum(c[k] * phi[k] for k in 1:K)   # p(u,v) = v' M(u) v

# 3) Gram matrices for SOS multipliers: σ_i = z' Q_i z
nz = length(z)
@variable(model, Q0[1:nz, 1:nz], PSD)
@variable(model, Q1[1:nz, 1:nz], PSD)
@variable(model, Q2[1:nz, 1:nz], PSD)
@variable(model, Q3[1:nz, 1:nz], PSD)

# Expand σ_i and the RHS polynomial:
function gram_poly(Q, z)
    # returns the polynomial z' Q z
    s = zero(z[1])
    for i in 1:length(z), j in 1:length(z)
        # enforce symmetry by only using upper triangle and doubling off-diagonal
        if i == j
            s += Q[i, j] * (z[i] * z[j])
        elseif i < j
            s += (Q[i, j] + Q[j, i]) * (z[i] * z[j]) / 2
        end
    end
    return s
end

σ0 = gram_poly(Q0, z)
σ1 = gram_poly(Q1, z)
σ2 = gram_poly(Q2, z)
σ3 = gram_poly(Q3, z)

rhs = σ0 + σ1 * g1 + σ2 * g2 + σ3 * g3   # linear in Q’s

# 4) Coefficient matching: coeffs of (p - rhs) on basis B must be zero
# DynamicPolynomials gives you coefficients in a chosen monomial basis:
p_coeffs = coefficients(p, B)              # affine in c
rhs_coeffs = coefficients(rhs, B)            # affine in Q’s
mons = B                                    # aligned monomial list

# Build linear equalities: p_coeffs[m] - rhs_coeffs[m] == 0  for all m in B
# Note: coefficients returns a vector matching B’s order.
@constraint(model, p_coeffs .== rhs_coeffs)

# 5) (Optional) Objective: e.g., minimize ||c||^2 or a convex quadratic from your projection/volume surrogate
@objective(model, Min, sum(c .^ 2))
optimize!(model)

println(termination_status(model))
println("c* = ", value.(c))
