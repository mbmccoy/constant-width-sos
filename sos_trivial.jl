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

# Correct spherical operator: M = P ∇^2 h P + (h - u⋅∇h) P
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

# ----- NEW: basis for h = [1, odd monomials ≤ deg_h] -----
function support_basis(deg_h::Int)
    @polyvar u1 u2 u3
    allH = monomials([u1, u2, u3], 0:deg_h)
    idx_const = findfirst(m -> degree(m) == 0, allH)
    odd_idx = findall(m -> isodd(degree(m)), allH)
    vcat(allH[idx_const], allH[odd_idx]...)
end

# ----- MINIMAL CHANGE: projection from c_target onto SOS-feasible slice -----
function project_coeffs_onto_SOS(c_target::Vector{Float64}; deg_h::Int=3, d_sos::Int=3, silent::Bool=false, max_iters::Int=300000)
    @polyvar u1 u2 u3 v1 v2 v3
    u = [u1, u2, u3]
    v = [v1, v2, v3]

    # Manifold polynomials
    g1 = 1 - (u1^2 + u2^2 + u3^2)    # 1 - u·u
    g2 = u1 * v1 + u2 * v2 + u3 * v3       # u·v
    g3 = 1 - (v1^2 + v2^2 + v3^2)    # 1 - v·v

    # Build basis and check target length
    Bh = support_basis(deg_h)         # [1, odd monomials...]
    N = length(Bh)
    @assert length(c_target) == N "c_target must be length $N for [1, odd monomials ≤ $deg_h]."

    # Model
    model = Model(scs_with_bridges)
    if silent == true
        set_silent(model)
    end
    set_optimizer_attribute(model, "max_iters", max_iters)

    # Decision: coefficients of h in this basis; pin constant to 1/2 (width=1)
    @variable(model, c[1:N])
    @constraint(model, c[1] == 0.5)

    # Optional: align target constant to 1/2 so objective compares apples-to-apples
    c_target = copy(c_target)
    c_target[1] = 0.5

    # h(u) = sum_i c[i] * Bh[i](u)
    h = zero(u1)
    for i in 1:N
        h += c[i] * Bh[i]
    end

    # p(u,v) = v' M(u) v, affine in c
    M = spherical_operator_M(h)
    p = zero(u1)
    for i in 1:3, j in 1:3
        p += v[i] * M[i, j] * v[j]
    end

    # SOS multipliers: σ_i = z' Q_i z
    z = monomials([u1, u2, u3, v1, v2, v3], 0:d_sos)
    nz = length(z)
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

    # Degree bookkeeping: for general deg_h, p is roughly ≤ deg_h+2 in (u,v)
    # RHS ≤ 2*d_sos + 2. Use a safe cap:
    degB = max(deg_h + 2, 2 * d_sos + 2)
    B = monomials([u1, u2, u3, v1, v2, v3], 0:degB)

    # Coefficient matching (linear equalities): p == rhs
    p_coeffs = coefficients(p, B)   # affine in c
    rhs_coeffs = coefficients(rhs, B)   # affine in Q*
    @constraint(model, p_coeffs .== rhs_coeffs)

    # Projection objective (convex)
    @objective(model, Min, sum((c .- c_target) .^ 2))

    optimize!(model)
    return model, Bh, value.(c)
end

# ----- Example usage -----
# Build a target vector in [1, odd monomials ≤ deg_h] basis
deg_h = 5
Bh = support_basis(deg_h)
N = length(Bh)
c_target = zeros(N);
c_target[1] = 0.5;
if N > 1
    c_target[2:end] .= 10.0 .* randn(N - 1)   # small odd perturbation
end

model, basis_used, c_proj = project_coeffs_onto_SOS(c_target; deg_h=deg_h, d_sos=3, silent=false)
println("status: ", termination_status(model))
println("‖c_proj - c_target‖₂ = ", norm(c_proj - c_target))
println("c_proj = ", c_proj)
