# sos_projection.jl
using JuMP
using DynamicPolynomials
using MultivariatePolynomials
using LinearAlgebra
using SCS
using MathOptInterface
const MOI = MathOptInterface

# ---------- Optimizer helper (SCS + bridges) ----------
function scs_with_bridges()
    opt = MOI.instantiate(SCS.Optimizer, with_bridge_type=Float64)
    return MOI.Bridges.full_bridge_optimizer(opt, Float64)
end

# ---------- Utilities ----------
polyI(n, x) = [i == j ? one(x) : zero(x) for i in 1:n, j in 1:n]

# Correct spherical operator: M = P ∇^2 h P + (h - u⋅∇h) P
function spherical_operator_M(h)
    @polyvar u1 u2 u3
    u = [u1, u2, u3]
    grad_h = [differentiate(h, s) for s in (u1, u2, u3)]
    H = [differentiate(differentiate(h, si), sj)
         for si in (u1, u2, u3), sj in (u1, u2, u3)]
    P = (
        let I3 = polyI(3, u1)
            I3 - u * u'
        end
    )
    udotg = u1 * grad_h[1] + u2 * grad_h[2] + u3 * grad_h[3]
    return P * H * P + (h - udotg) * P
end

# Basis for h = [1, odd monomials ≤ deg_h]
function support_basis(deg_h::Int)
    @polyvar u1 u2 u3
    allH = monomials([u1, u2, u3], 0:deg_h)
    idx_const = findfirst(m -> degree(m) == 0, allH)
    odd_idx = findall(m -> isodd(degree(m)), allH)
    vcat(allH[idx_const], allH[odd_idx]...)
end

# Build monomial vector z(u,v) whose entries are polynomials in u times a single v_j (linear in v)
# mu degree controls how rich coefficients a_rj(u) can be; σ0 = (A(u) v)'(A(u) v) is v-quadratic
function z_linear_in_v(mu_deg::Int)
    @polyvar u1 u2 u3 v1 v2 v3
    mu = monomials([u1, u2, u3], 0:mu_deg)      # u-only monomials up to mu_deg
    z = Vector{eltype(mu[1] * v1)}()
    for m in mu
        push!(z, m * v1)
        push!(z, m * v2)
        push!(z, m * v3)
    end
    return z
end

# Correct Gram expansion: z'Qz = sum_i Qii z_i^2 + sum_{i<j} 2 Qij z_i z_j
function gram_poly(Q, z)
    s = zero(z[1])
    n = length(z)
    for i in 1:n
        s += Q[i, i] * (z[i]^2)
        for j in i+1:n
            s += 2 * Q[i, j] * (z[i] * z[j])
        end
    end
    return s
end

# ---------- Projection onto SOS-feasible slice ----------
function project_coeffs_onto_SOS(c_target::Vector{Float64};
    deg_h::Int=5,            # degree for h(u)
    deg_lambda::Int=1,       # degree for free multipliers on equalities
    silent::Bool=false,
    max_iters::Int=300000)

    # Indeterminates
    @polyvar u1 u2 u3 v1 v2 v3
    u = [u1, u2, u3]
    v = [v1, v2, v3]

    # Manifold equalities (tangent bundle at unit sphere)
    g1 = 1 - (u1^2 + u2^2 + u3^2)  # 1 - u·u
    g2 = u1 * v1 + u2 * v2 + u3 * v3     # u·v
    g3 = 1 - (v1^2 + v2^2 + v3^2)  # 1 - v·v

    # Basis and target in [1, odd monomials ≤ deg_h]
    Bh = support_basis(deg_h)
    N = length(Bh)
    @assert length(c_target) == N "c_target must be length $N (basis [1, odd monomials ≤ $deg_h])."

    # Model
    model = Model(scs_with_bridges)
    if silent
        set_silent(model)
    end
    set_optimizer_attribute(model, "max_iters", max_iters)

    # Decision: support coefficients; constant pinned to 1/2 (width = 1)
    @variable(model, c[1:N])
    @constraint(model, c[1] == 0.5)

    # h(u) = Σ c_i Bh_i(u)
    h = zero(u1)
    for i in 1:N
        h += c[i] * Bh[i]
    end

    # p(u,v) = v' M(u) v  (affine in c)
    M = spherical_operator_M(h)
    p = zero(u1)
    for i in 1:3, j in 1:3
        p += v[i] * M[i, j] * v[j]
    end

    # ----- SOS part restricted to be quadratic in v -----
    # Choose u-degree for the linear-in-v forms: mu_deg = floor((deg_h + 2)/2)
    mu_deg = Int(floor((deg_h + 2) / 2))
    z = z_linear_in_v(mu_deg)            # entries are m(u)*v_j
    nz = length(z)
    @variable(model, Q0[1:nz, 1:nz], PSD)
    sigma0 = gram_poly(Q0, z)            # σ0(u,v) = z' Q0 z

    # ----- Free multipliers on equalities (low degree) -----
    W = monomials([u1, u2, u3, v1, v2, v3], 0:deg_lambda)
    nW = length(W)
    @variable(model, alpha1[1:nW])
    lambda1 = sum(alpha1[k] * W[k] for k in 1:nW)
    @variable(model, alpha2[1:nW])
    lambda2 = sum(alpha2[k] * W[k] for k in 1:nW)
    @variable(model, alpha3[1:nW])
    lambda3 = sum(alpha3[k] * W[k] for k in 1:nW)

    # Certificate identity (global polynomial identity)
    rhs = sigma0 + lambda1 * g1 + lambda2 * g2 + lambda3 * g3

    # ----- Coefficient matching up to exact degree D = deg_h + 4 -----
    D = deg_h + 4
    B = monomials([u1, u2, u3, v1, v2, v3], 0:D)

    p_coeffs = coefficients(p, B)   # affine in c
    rhs_coeffs = coefficients(rhs, B)   # affine in Q0, alpha*
    @constraint(model, p_coeffs .== rhs_coeffs)

    # Projection objective
    @objective(model, Min, sum((c .- c_target) .^ 2))
    optimize!(model)

    return model, Bh, value.(c)
end

# ---------- Example run ----------
if abspath(PROGRAM_FILE) == @__FILE__
    deg_h = 5
    Bh = support_basis(deg_h)
    N = length(Bh)
    c_target = zeros(N)
    c_target[1] = 0.5
    if N > 1
        c_target[2:end] .= 10.0 .* randn(N - 1)   # large odd perturbation
    end

    model, basis_used, c_proj = project_coeffs_onto_SOS(c_target; deg_h=deg_h, deg_lambda=1, silent=false)

    println("status: ", termination_status(model))
    println("objective_value (LS) = ", objective_value(model))
    println("||c_proj - c_target||₂ = ", norm(c_proj - c_target))
    println("c_proj[1:10] = ", c_proj[1:min(10, length(c_proj))])

    # Optional sanity checks:
    # Q0val = value.(JuMP.all_variables(model)[1])  # or grab value.(Q0) directly if in scope
    # eval residual on random manifold samples, etc.
end
