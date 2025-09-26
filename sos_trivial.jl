using JuMP
using DynamicPolynomials
using LinearAlgebra
using SCS
using MathOptInterface
const MOI = MathOptInterface

# SCS with MOI bridges (free)
function scs_with_bridges()
    opt = MOI.instantiate(SCS.Optimizer, with_bridge_type=Float64)
    return MOI.Bridges.full_bridge_optimizer(opt, Float64)
end

# Polynomial identity: P = I - u u'
polyI(n, x) = [i == j ? one(x) : zero(x) for i in 1:n, j in 1:n]

# Build M(u) = P ∇^2 h P + (h - u⋅∇h) P  (correct spherical operator)
function spherical_operator_M(h)
    @polyvar u1 u2 u3
    u = [u1, u2, u3]
    ∇h = [differentiate(h, s) for s in (u1, u2, u3)]
    H = [differentiate(differentiate(h, si), sj) for si in (u1, u2, u3), sj in (u1, u2, u3)]
    P = (
        let I3 = polyI(3, u1)
            I3 - u * u'
        end
    )
    udot∇h = u1 * ∇h[1] + u2 * ∇h[2] + u3 * ∇h[3]
    return P * H * P + (h - udot∇h) * P
end

# Certify feasibility for h = 1/2 + ε*(u1^3 + u2^3 + u3^3)
function certify_cubic_perturbation(eps; d_sos::Int=2, silent::Bool=true)
    @polyvar u1 u2 u3 v1 v2 v3
    u = [u1, u2, u3]
    v = [v1, v2, v3]

    # manifold polynomials
    g1 = 1 - (u1^2 + u2^2 + u3^2)    # 1 - u·u
    g2 = u1 * v1 + u2 * v2 + u3 * v3       # u·v
    g3 = 1 - (v1^2 + v2^2 + v3^2)    # 1 - v·v

    # support function: constant + small odd cubic
    h = 0.5 + eps * (u1^3 + u2^3 + u3^3)

    # spherical operator and scalarization p(u,v)
    M = spherical_operator_M(h)
    p = zero(u1)
    for i in 1:3, j in 1:3
        p += v[i] * M[i, j] * v[j]
    end

    # SOS multipliers σ_i = z' Q_i z
    z = monomials([u1, u2, u3, v1, v2, v3], 0:d_sos)
    nz = length(z)

    model = Model(scs_with_bridges)
    if silent
        set_silent(model)
    end
    #set_optimizer_attribute(model, "eps", 1e-6)
    set_optimizer_attribute(model, "max_iters", 300000)

    @variable(model, Q0[1:nz, 1:nz], PSD)
    @variable(model, Q1[1:nz, 1:nz], PSD)
    @variable(model, Q2[1:nz, 1:nz], PSD)
    @variable(model, Q3[1:nz, 1:nz], PSD)

    function gram_poly(Q, z)
        s = zero(z[1])
        @inbounds for i in 1:length(z), j in i:length(z)
            s += (i == j ? Q[i, j] : (Q[i, j] + Q[j, i]) / 2) * (z[i] * z[j])
        end
        return s
    end

    σ0 = gram_poly(Q0, z)
    σ1 = gram_poly(Q1, z)
    σ2 = gram_poly(Q2, z)
    σ3 = gram_poly(Q3, z)
    rhs = σ0 + σ1 * g1 + σ2 * g2 + σ3 * g3

    # degree bookkeeping: p has deg 4 in (u,v) for cubic h; RHS up to 2*d_sos + 2
    degB = max(4, 2 * d_sos + 2)
    B = monomials([u1, u2, u3, v1, v2, v3], 0:degB)

    p_coeffs = coefficients(p, B)
    rhs_coeffs = coefficients(rhs, B)
    @constraint(model, p_coeffs .== rhs_coeffs)

    @objective(model, Min, 0.0)
    optimize!(model)

    return termination_status(model)
end

# ---- Try it ----
for eps in (1e-3, 3e-3, 1e-2)
    stat = certify_cubic_perturbation(eps; d_sos=3, silent=false)
    println("eps = ", eps, "  status = ", stat)
    if stat != MOI.OPTIMAL
        println("  (hint: try smaller eps or d_sos=3)")
    end
end
