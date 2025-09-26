using JuMP
using DynamicPolynomials
using LinearAlgebra
using SCS
using MathOptInterface
const MOI = MathOptInterface

# ---------- Helper: SCS with full bridges (needed for PSD cones) ----------
function scs_with_bridges()
    opt = MOI.instantiate(SCS.Optimizer, with_bridge_type=Float64)
    return MOI.Bridges.full_bridge_optimizer(opt, Float64)
end

# ---------- Build the projection SDP ----------
function project_support_onto_SOS(c_target::Vector{Float64}; deg_h::Int=3, d_sos::Int=2)
    # Indeterminates
    @polyvar u1 u2 u3 v1 v2 v3
    u = [u1, u2, u3]
    v = [v1, v2, v3]

    # Manifold polynomials
    g1 = 1 - (u1^2 + u2^2 + u3^2)   # 1 - u·u
    g2 = u1 * v1 + u2 * v2 + u3 * v3      # u·v
    g3 = 1 - (v1^2 + v2^2 + v3^2)   # 1 - v·v

    # Monomial basis for h: keep constant + odd-degree monomials only
    allH = monomials([u1, u2, u3], 0:deg_h)
    idx_const = findfirst(m -> degree(m) == 0, allH)
    odd_idx = findall(m -> isodd(degree(m)), allH)
    Bh = vcat(allH[idx_const], allH[odd_idx]...)   # [1, odd monomials...]
    N = length(Bh)
    @assert length(c_target) == N "c_target has wrong length; expected $(N) (constant + odd monomials up to degree $deg_h)."

    # Decision coefficients for h (constant fixed to 1/2; others variable)
    model = Model(scs_with_bridges)
    #set_silent(model)
    #set_optimizer_attribute(model, "eps", 1e-6)
    set_optimizer_attribute(model, "max_iters", 300000)

    @variable(model, c[1:N])    # c[1] is the constant; we will fix it to 1/2
    @constraint(model, c[1] == 0.5)

    # Optional: if user gave a non-1/2 constant in c_target, overwrite for projection target consistency
    c_target = copy(c_target)
    c_target[1] = 0.5

    # Build h(u) = sum c_i * Bh[i](u)
    h = zero(u1)
    for i in 1:N
        h += c[i] * Bh[i]
    end

    # Projector P(u) = I - u*u'
    polyI(n, x) = [i == j ? one(x) : zero(x) for i in 1:n, j in 1:n]
    P = (
        let I3 = polyI(3, u1)
            I3 - u * u'
        end
    )

    # Ambient Hessian ∇^2 h (treat h as polynomial in u); then M = P(∇^2 h + h I)P
    # Build Hessian entries explicitly
    H = [differentiate(differentiate(h, symi), symj) for symi in (u1, u2, u3), symj in (u1, u2, u3)]
    I3 = polyI(3, u1)
    M = P * (H + h .* I3) * P   # matrix polynomial M(u)

    # Scalarization p(u,v) = v' M v (affine in c)
    p = zero(u1)
    for i in 1:3, j in 1:3
        p += v[i] * M[i, j] * v[j]
    end

    # SOS multipliers σ_i = z' Q_i z with degree d_sos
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

    rhs = σ0 + σ1 * g1 + σ2 * g2 + σ3 * g3    # linear in Q's

    # Coefficient basis for equality (enough degree to capture p and multipliers)
    B = monomials([u1, u2, u3, v1, v2, v3], 0:(2*d_sos+max(2, deg_h)+2))

    # Coefficient matching: p == rhs
    p_coeffs = coefficients(p, B)     # affine in c
    rhs_coeffs = coefficients(rhs, B)     # affine in Q's
    @constraint(model, p_coeffs .== rhs_coeffs)

    # ---- Constant width: zero out EVEN degrees (beyond the constant)
    # Our Bh already excludes even monomials, so nothing else to do here.

    # Projection objective: minimize ||c - c_target||^2 over the variable part (including constant pinned to 1/2)
    @objective(model, Min, sum((c .- c_target) .^ 2))

    optimize!(model)
    return model, Bh, value.(c)
end

# ---------------- Example usage ----------------
# Build a target coefficient vector c_target for deg_h=3: basis Bh = [1, u1, u2, u3, (degree-3 odd monomials...)]
deg_h = 3
@polyvar u1 u2 u3
allH = monomials([u1, u2, u3], 0:deg_h)
idx_const = findfirst(m -> degree(m) == 0, allH)
odd_idx = findall(m -> isodd(degree(m)), allH)
Bh = vcat(allH[idx_const], allH[odd_idx]...)
N = length(Bh)

# Example target (put whatever you got from your grid-fit, **in this same basis order**):
c_target = zeros(Float64, N)
c_target[1] = 0.5                  # constant width: constant must be 1/2
if N >= 4
    c_target[2:4] .= [0.1, -0.07, 0.05]  # some odd degree-1 terms
end

model, Bh_out, c_proj = project_support_onto_SOS(c_target; deg_h=deg_h, d_sos=2)
println("status: ", termination_status(model))
println("‖c_proj - c_target‖ = ", norm(c_proj - c_target))
println("c_proj = ", c_proj)
