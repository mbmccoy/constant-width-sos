using JuMP
using DynamicPolynomials
using MultivariatePolynomials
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

# Basis for h = [1, odd monomials ≤ deg_h]
function support_basis(deg_h::Int)
    @polyvar u1 u2 u3
    allH = monomials([u1, u2, u3], 0:deg_h)
    idx_const = findfirst(m -> degree(m) == 0, allH)
    odd_idx = findall(m -> isodd(degree(m)), allH)
    vcat(allH[idx_const], allH[odd_idx]...)
end

function project_coeffs_onto_SOS(c_target::Vector{Float64};
    deg_h::Int=5,           # degree for h(u)
    d_sos::Int=3,           # degree for z in σ0 = z'Q0 z
    deg_λ::Int=2,           # degree for free multipliers λ1,λ2,λ3
    silent::Bool=false,
    max_iters::Int=300000)

    @polyvar u1 u2 u3 v1 v2 v3
    u = [u1, u2, u3]
    v = [v1, v2, v3]

    # Manifold equalities
    g1 = 1 - (u1^2 + u2^2 + u3^2)   # 1 - u·u  = 0
    g2 = u1 * v1 + u2 * v2 + u3 * v3      # u·v      = 0
    g3 = 1 - (v1^2 + v2^2 + v3^2)   # 1 - v·v  = 0

    # Basis and target
    Bh = support_basis(deg_h)
    N = length(Bh)
    @assert length(c_target) == N "c_target must be length $N (basis [1, odd monomials ≤ $deg_h])."
    c_target = copy(c_target)

    # Don't enforce this here; if we change the objective to something else, 
    # setting c_target[1] = 0.5 may not lead to the correct output.
    # c_target[1] = 0.5  # width=1 consistency

    # Model
    model = Model(scs_with_bridges)
    if silent
        set_silent(model)
    end
    set_optimizer_attribute(model, "max_iters", max_iters)

    # Decision: coefficients of h in this basis; pin constant
    @variable(model, c[1:N])
    @constraint(model, c[1] == 0.5)

    # h(u) = sum c_i Bh_i(u)
    h = zero(u1)
    for i in 1:N
        h += c[i] * Bh[i]
    end

    # Build p(u,v) = v' M(u) v (affine in c)
    M = spherical_operator_M(h)
    p = zero(u1)
    for i in 1:3, j in 1:3
        p += v[i] * M[i, j] * v[j]
    end
    println("p: ", p)

    # ---- SOS + FREE multipliers (MINIMAL CHANGE) ----
    # σ0 = z' Q0 z (SOS), λi free polynomials of degree ≤ deg_λ
    z = monomials([u1, u2, u3, v1, v2, v3], 0:d_sos)
    nz = length(z)
    @variable(model, Q0[1:nz, 1:nz], PSD)
    function gram_poly(Q, z)
        s = zero(z[1])
        for i in eachindex(z), j in i:lastindex(z)
            s += (i == j ? Q[i, j] : (Q[i, j] + Q[j, i]) / 2) * (z[i] * z[j])
        end
        return s
    end
    σ0 = gram_poly(Q0, z)

    println("σ0: ", σ0)

    # Free multipliers λ1, λ2, λ3
    W = monomials([u1, u2, u3, v1, v2, v3], 0:deg_λ)
    nW = length(W)
    @variable(model, α1[1:nW])
    λ1 = sum(α1[k] * W[k] for k in 1:nW)
    @variable(model, α2[1:nW])
    λ2 = sum(α2[k] * W[k] for k in 1:nW)
    @variable(model, α3[1:nW])
    λ3 = sum(α3[k] * W[k] for k in 1:nW)

    # Certificate: p == σ0 + λ1*g1 + λ2*g2 + λ3*g3
    rhs = σ0 + λ1 * g1 + λ2 * g2 + λ3 * g3

    # Coefficient matching on a tight basis
    # deg(p) for deg_h=5 is ≤ 6; RHS deg ≤ max(2*d_sos, deg_λ+2). Use safe cap:
    degB = max(deg_h + 4, 2 * d_sos, deg_λ + 2)
    println("Using basis degree ≤ $degB for coefficient matching.")
    B = monomials([u1, u2, u3, v1, v2, v3], 0:degB)

    p_coeffs = coefficients(p, B)   # affine in c
    println("p_coeffs: ", p_coeffs)
    rhs_coeffs = coefficients(rhs, B)   # affine in Q0, α*
    println("rhs_coeffs: ", rhs_coeffs)
    @constraint(model, p_coeffs .== rhs_coeffs)

    # Projection objective (convex)
    @objective(model, Min, sum((c .- c_target) .^ 2))
    optimize!(model)

    return model, Bh, value.(c)
end

# ----- Example usage -----
deg_h = 3
Bh = support_basis(deg_h)
println("Basis size for deg_h=$deg_h: ", length(Bh))
println("Basis: ", Bh)
N = length(Bh)
c_target = zeros(N);
c_target[1] = -0.5;
if N > 1
    c_target[2:end] .= 1000.0 .* randn(N - 1)   # BIG odd perturbation
end

model, basis_used, c_proj = project_coeffs_onto_SOS(c_target; deg_h=deg_h, d_sos=3, deg_λ=1, silent=false)

println("status: ", termination_status(model))
println("objective_value (LS) = ", objective_value(model))   # should be >= 0 (up to 1e-8)
println("‖c_proj - c_target‖₂ = ", norm(c_proj - c_target))
println("c_proj[1:10] = ", c_proj[1:min(10, length(c_proj))])
