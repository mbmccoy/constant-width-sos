# Julia 1.10+
using JuMP
using SumOfSquares
using DynamicPolynomials
using SCS
using MathOptInterface
using Hypatia

const MOI = MathOptInterface

# Use SCS + bridges (or swap for MosekTools.Optimizer)
#model = Model(() -> MOI.Bridges.full_bridge_optimizer(SCS.Optimizer(), Float64))
model = Model(() -> Hypatia.Optimizer(verbose=false))
#set_silent(model)
#set_optimizer_attribute(model, "eps", 1e-6)
#set_optimizer_attribute(model, "max_iters", 200000)

@polyvar u1 u2 u3
u = [u1, u2, u3]
sphere_poly = u1^2 + u2^2 + u3^2 - 1

polyI(n, x) = [i == j ? one(x) : zero(x) for i = 1:n, j = 1:n]
P = (
    let I3 = polyI(3, u1)
        I3 - u * u'
    end
)


# --- build a random symmetric polynomial matrix M(u) with Mu=0
#     (You will replace this block by your M(u) from h)
degM = 3                                # degree bound for M entries
monsM = monomials(u, 0:degM-2)          # keep degree sane after P * (...) * P
coeff = () -> 0.3 * randn()
R = [sum(coeff() * m for m in monsM) for _ in 1:3, __ in 1:3]  # random poly entries
R = 0.5 * (R + transpose(R))              # symmetrize
M_raw = R
M = P * M_raw * P                       # guarantees M(u)u = 0 for all u

# --- declare the "projected" polynomial matrix M̃(u) with same structure/degree
#     Represent each entry as free polynomial of deg ≤ degM- we also enforce M̃ u = 0 by construction.
monsT = monomials(u, 0:degM-2)          # degree budget for M̃ entries *before* projection
model = Model(SCS.Optimizer)
set_silent(model)

@variable(model, C[1:3, 1:3, 1:length(monsT)])  # coefficients for a symmetric template
Mtilde_raw = [sum(C[i, j, k] * monsT[k] for k in 1:length(monsT)) for i in 1:3, j in 1:3]
# symmetrize decision matrix
Mtilde_raw = 0.5 * (Mtilde_raw + transpose(Mtilde_raw))
Mtilde = P * Mtilde_raw * P   # enforce M̃(u)u=0 structurally

# --- scalar invariants: tr and e2
trMtilde = sum(Mtilde[i, i] for i in 1:3)
# e2 = 1/2 * ((tr M)^2 - tr(M^2))
function trace_square(M)
    # tr(M^2) = sum_{i,j} M_ij M_ji = sum_{i,j} M_ij^2 since M is symmetric
    s = zero(M[1, 1])
    for i in 1:3, j in 1:3
        s += M[i, j] * M[j, i]
    end
    return s
end
e2Mtilde = 0.5 * (trMtilde^2 - trace_square(Mtilde))

# --- SOS multipliers of modest degree
degSOS = 2                    # tweak if needed
monsS = monomials(u, 0:degSOS)

@variable(model, τ[1:length(monsS)])
@variable(model, η[1:length(monsS)])
tau = sum(τ[k] * monsS[k] for k in 1:length(monsS))
eta = sum(η[k] * monsS[k] for k in 1:length(monsS))

# --- SOS constraints on the sphere: p(u) - m(u)*(u·u-1) ∈ Σ[u]
# tr >= 0 on S^2
#@constraint(model, trMtilde - tau * sphere_poly in SOSCone())
#@constraint(model, trMtilde - tau * sphere_poly in SOSCone())
@constraint(model, trMtilde - tau * sphere_poly in SOSCone())
# e2 >= 0 on S^2
#@constraint(model, e2Mtilde - eta * sphere_poly in SOSCone())
#@constraint(model, e2Mtilde - eta * sphere_poly in SOSCone())
@constraint(model, e2Mtilde - eta * sphere_poly in SOSCone())


# --- objective: least-squares projection of coefficients of M̃ to M
# build coefficient mismatch over a chosen monomial basis (same monsM as above)
function coeff_vec(poly, basis)
    # returns the vector of coefficients of "poly" w.r.t "basis"
    # Any monomial not in basis is silently ignored
    c = zeros(affine_dimension(poly))
    # PolyJuMP / DynamicPolynomials iterate (monomial, coefficient) pairs via coefficients
    d = Dict(terms(poly) .=> coefficients(poly))
    return [get(d, m, 0.0) for m in basis]
end

basis = monomials(u, 0:degM)  # coefficient basis for objective
mismatch_terms = Polynomial[]
for i in 1:3, j in 1:3
    push!(mismatch_terms, Mtilde[i, j] - M[i, j])
end

# Quadratic objective: sum of squared coefficient differences
# (Use JuMP's quadratic form by expanding coefficients explicitly)
coeff_diffs = Any[]
for p in mismatch_terms
    c = coefficients(p, basis)
    for (idx, val) in enumerate(c)
        push!(coeff_diffs, val)  # val is affine in decision vars
    end
end

@objective(model, Min, sum(x^2 for x in coeff_diffs))

optimize!(model)

println("status = ", termination_status(model))
# You can now extract the projected matrix M̃(u) from C and test it on random points for sanity.
