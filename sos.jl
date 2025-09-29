using JuMP, DynamicPolynomials, MultivariatePolynomials, LinearAlgebra, SCS, MathOptInterface
const MOI = MathOptInterface

# SCS with bridges (free)
function scs_with_bridges()
    opt = MOI.instantiate(SCS.Optimizer, with_bridge_type=Float64)
    return MOI.Bridges.full_bridge_optimizer(opt, Float64)
end

# Build projector I - uu'
polyI(n, x) = [i == j ? one(x) : zero(x) for i in 1:n, j in 1:n]

function project_support_onto_SOS(c_target::Vector{Float64}; deg_h::Int=3, d_sos::Int=3)
    @polyvar u1 u2 u3 v1 v2 v3
    u = [u1, u2, u3]
    v = [v1, v2, v3]

    # Manifold constraints
    g1 = 1 - (u1^2 + u2^2 + u3^2)   # 1 - u·u
    g2 = u1 * v1 + u2 * v2 + u3 * v3      # u·v
    g3 = 1 - (v1^2 + v2^2 + v3^2)   # 1 - v·v

    # Basis for h: constant + odd monomials up to deg_h
    allH = monomials([u1, u2, u3], 0:deg_h)
    idx_const = findfirst(m -> degree(m) == 0, allH)
    odd_idx = findall(m -> isodd(degree(m)), allH)
    Bh = vcat(allH[idx_const], allH[odd_idx]...)
    N = length(Bh)
    @assert length(c_target) == N "c_target must match [1, odd mons ≤ $deg_h] basis length $N"
    c_target = copy(c_target)
    c_target[1] = 0.5  # enforce width=1 target consistency

    model = Model(scs_with_bridges)
    #set_silent(model)  # I want to see the output
    #set_optimizer_attribute(model, "eps", 1e-6)  # Unrecognized option passed to SCS solver: eps
    set_optimizer_attribute(model, "max_iters", 300000)

    @variable(model, c[1:N])
    @constraint(model, c[1] == 0.5)    # constant width

    # h(u)
    h = zero(u1)
    for i in 1:N
        h += c[i] * Bh[i]
    end

    # Grad and Hess of h(u)
    ∇h = [differentiate(h, s) for s in (u1, u2, u3)]
    H = [differentiate(differentiate(h, si), sj)
         for si in (u1, u2, u3), sj in (u1, u2, u3)]

    # Spherical operator: M = P∇^2hP + (h - u⋅∇h) P
    P = (
        let I3 = polyI(3, u1)
            I3 - u * u'
        end
    )
    udot∇h = u1 * ∇h[1] + u2 * ∇h[2] + u3 * ∇h[3]
    I3 = polyI(3, u1)
    M = P * H * P + (h - udot∇h) * P

    # p(u,v) = v' M v  (affine in c)
    p = zero(u1)
    for i in 1:3, j in 1:3
        p += v[i] * M[i, j] * v[j]
    end

    # SOS multipliers σ_i = z'Q_i z
    z = monomials([u1, u2, u3, v1, v2, v3], 0:d_sos)
    nz = length(z)
    @variable(model, Q0[1:nz, 1:nz], PSD)
    @variable(model, Q1[1:nz, 1:nz], PSD)
    @variable(model, Q2[1:nz, 1:nz], PSD)
    @variable(model, Q3[1:nz, 1:nz], PSD)

    function gram_poly(Q, z)
        s = zero(z[1])
        @inbounds for i in eachindex(z), j in i:lastindex(z)
            s += (i == j ? Q[i, j] : (Q[i, j] + Q[j, i]) / 2) * (z[i] * z[j])
        end
        return s
    end
    σ0 = gram_poly(Q0, z)
    σ1 = gram_poly(Q1, z)
    σ2 = gram_poly(Q2, z)
    σ3 = gram_poly(Q3, z)

    rhs = σ0 + σ1 * g1 + σ2 * g2 + σ3 * g3

    # Coefficient basis (big enough): degree of p is ≤ deg_h + (deg_h-2) + 2 ≤ 2*deg_h
    # RHS degrees: up to 2*d_sos + 2, so take the max.
    degB = max(2 * deg_h, 2 * d_sos + 2)
    B = monomials([u1, u2, u3, v1, v2, v3], 0:degB)

    p_coeffs = coefficients(p, B)
    rhs_coeffs = coefficients(rhs, B)
    @constraint(model, p_coeffs .== rhs_coeffs)

    # Projection objective
    @objective(model, Min, sum((c .- c_target) .^ 2))
    optimize!(model)
    return model, Bh, value.(c)
end

# ---------- Nontrivial constant-width example ----------
# deg_h = 3 gives constant + odd deg-1 + odd deg-3
deg_h = 3
@polyvar u1 u2 u3
allH = monomials([u1, u2, u3], 0:deg_h)
Bh = vcat(allH[findfirst(m -> degree(m) == 0, allH)], allH[findall(m -> isodd(degree(m)), allH)]...)
N = length(Bh)

# Construct a nonzero odd target (random small coefficients), constant = 1/2
c_target = zeros(N);
c_target[1] = 0.5;
if N > 1
    c_target[2:end] .= 0.005 .* randn(N - 1)  # small perturbation from the sphere
end

model, Bh_out, c_proj = project_support_onto_SOS(c_target; deg_h=deg_h, d_sos=4)
println("status: ", termination_status(model))
println("||c_proj - c_target|| = ", norm(c_proj - c_target))
println("c_proj = ", c_proj)
