# constant_width_3d.jl (v1.1)
# Minimal-volume constant-width body (3D) via polynomial support function + collocation convexity.
using Pkg
Pkg.activate(temp=true)
Pkg.add(["JuMP", "Ipopt", "SpecialFunctions"])

using JuMP, Ipopt
using SpecialFunctions: gamma
import LinearAlgebra: I, tr
using Base.MathConstants: π
using LinearAlgebra: dot
using Printf: @printf, @sprintf
using SumOfSquares
using DynamicPolynomials
using SemialgebraicSets
using MultivariatePolynomials
using SCS
using MathOptInterface
using JSON, Dates, Printf


const MOI = MathOptInterface

# ----------------------------
# Utilities: monomial basis
# ----------------------------

function degree_triples(deg::Int)
    triples = Tuple{Int,Int,Int}[]
    for i in 0:deg, j in 0:(deg-i)
        k = deg - i - j
        push!(triples, (i, j, k))
    end
    triples
end

function build_basis(d::Int)
    @assert isodd(d) && d ≥ 3
    degs = [ℓ for ℓ in 3:2:d] # odd degrees ≥3 (skip 1 to kill translations)
    idx_of = Dict{Tuple{Int,Int,Int},Int}()
    triples = Tuple{Int,Int,Int}[]
    for ℓ in degs
        append!(triples, degree_triples(ℓ))
    end
    for (k, t) in enumerate(triples)
        idx_of[t] = k
    end
    return triples, idx_of, degs
end

# Evaluate monomial and its derivatives at u (unit vector)
@inline function monom_eval_grad_hess(u::NTuple{3,Float64}, ijk::NTuple{3,Int})
    x, y, z = u
    i, j, k = ijk
    # value
    val = (i == 0 ? 1.0 : x^i) * (j == 0 ? 1.0 : y^j) * (k == 0 ? 1.0 : z^k)
    # gradient
    gx = (i == 0 ? 0.0 : i * x^(i - 1)) * (j == 0 ? 1.0 : y^j) * (k == 0 ? 1.0 : z^k)
    gy = (j == 0 ? 0.0 : j * y^(j - 1)) * (i == 0 ? 1.0 : x^i) * (k == 0 ? 1.0 : z^k)
    gz = (k == 0 ? 0.0 : k * z^(k - 1)) * (i == 0 ? 1.0 : x^i) * (j == 0 ? 1.0 : y^j)
    # Hessian entries (row-major 3x3)
    hxx = (i ≥ 2 ? i * (i - 1) * x^(i - 2) : 0.0) * (j == 0 ? 1.0 : y^j) * (k == 0 ? 1.0 : z^k)
    hyy = (j ≥ 2 ? j * (j - 1) * y^(j - 2) : 0.0) * (i == 0 ? 1.0 : x^i) * (k == 0 ? 1.0 : z^k)
    hzz = (k ≥ 2 ? k * (k - 1) * z^(k - 2) : 0.0) * (i == 0 ? 1.0 : x^i) * (j == 0 ? 1.0 : y^j)
    hxy = (i ≥ 1 && j ≥ 1 ? i * j * x^(i - 1) * y^(j - 1) : 0.0) * (k == 0 ? 1.0 : z^k)
    hxz = (i ≥ 1 && k ≥ 1 ? i * k * x^(i - 1) * z^(k - 1) : 0.0) * (j == 0 ? 1.0 : y^j)
    hyz = (j ≥ 1 && k ≥ 1 ? j * k * y^(j - 1) * z^(k - 1) : 0.0) * (i == 0 ? 1.0 : x^i)
    H = (hxx, hxy, hxz, hxy, hyy, hyz, hxz, hyz, hzz)
    return val, (gx, gy, gz), H
end

# ----------------------------
# Nearly-uniform sphere nodes
# ----------------------------
function fib_sphere(n::Int)
    pts = NTuple{3,Float64}[]
    φ = (1 + sqrt(5.0)) / 2
    for k in 0:n-1
        z = 1 - 2 * (k + 0.5) / n
        r = sqrt(max(0.0, 1 - z * z))
        θ = 2π * (k / φ)
        x = r * cos(θ)
        y = r * sin(θ)
        push!(pts, (x, y, z))
    end
    pts
end

# ----------------------------
# Sphere integrals of monomials (exact, even exponents only)
# ∫_{S^2} x^{2a} y^{2b} z^{2c} dσ = 2 Γ(a+1/2) Γ(b+1/2) Γ(c+1/2) / Γ(a+b+c+3/2)
# ----------------------------
function sphere_int_monomial(i::Int, j::Int, k::Int)
    if isodd(i) || isodd(j) || isodd(k)
        return 0.0
    end
    a = i ÷ 2
    b = j ÷ 2
    c = k ÷ 2
    return 2.0 * gamma(a + 0.5) * gamma(b + 0.5) * gamma(c + 0.5) / gamma(a + b + c + 1.5)
end

# Build quadratic forms for ∫ g^2 and ∫ ||∇_S g||^2 using monomial basis
function build_objective_matrices(triples::Vector{Tuple{Int,Int,Int}})
    n = length(triples)
    M = zeros(Float64, n, n)   # for ∫ g^2
    G = zeros(Float64, n, n)   # for ∫ ||∇_S g||^2

    # helper: grad monomial data
    grad_terms(t) = (
        t[1] == 0 ? (0.0, (0, 0, 0)) : (t[1], (t[1] - 1, t[2], t[3])),
        t[2] == 0 ? (0.0, (0, 0, 0)) : (t[2], (t[1], t[2] - 1, t[3])),
        t[3] == 0 ? (0.0, (0, 0, 0)) : (t[3], (t[1], t[2], t[3] - 1))
    )

    for a in 1:n, b in 1:n
        i1, j1, k1 = triples[a]
        i2, j2, k2 = triples[b]

        # ∫ m_a m_b
        M[a, b] = sphere_int_monomial(i1 + i2, j1 + j2, k1 + k2)

        # ∫ ||∇g||^2 cross-term
        (cax, eax), (cay, eay), (caz, eaz) = grad_terms(triples[a])
        (cbx, ebx), (cby, eby), (cbz, ebz) = grad_terms(triples[b])

        graddot = 0.0
        if cax > 0 && cbx > 0
            graddot += cax * cbx * sphere_int_monomial(eax[1] + ebx[1], eax[2] + ebx[2], eax[3] + ebx[3])
        end
        if cay > 0 && cby > 0
            graddot += cay * cby * sphere_int_monomial(eay[1] + eby[1], eay[2] + eby[2], eay[3] + eby[3])
        end
        if caz > 0 && cbz > 0
            graddot += caz * cbz * sphere_int_monomial(eaz[1] + ebz[1], eaz[2] + ebz[2], eaz[3] + ebz[3])
        end

        # ∫ (x·∇g)^2 cross-term: for monomial of degree r, x·∇m = r m
        deg_a = i1 + j1 + k1
        deg_b = i2 + j2 + k2
        xdot = (deg_a * deg_b) * M[a, b]

        G[a, b] = graddot - xdot
    end
    return M, G
end

# ----------------------------
# Build & solve NLP with JuMP + Ipopt
# ----------------------------
function solve_min_volume(d::Int=5; ngrid::Int=300, eps::Float64=1e-4)
    println("Building basis with d=$d ...")
    triples, idx_of, _ = build_basis(d)
    n = length(triples)
    println("Number of coefficients (odd degrees ≥3): $n")

    println("Precomputing objective matrices ...")
    M, G = build_objective_matrices(triples)
    Q = 0.5 * M .- 0.25 * G
    const_term = π / 6

    println("Generating sphere nodes ...")
    U = fib_sphere(ngrid)
    x = [U[k][1] for k in 1:ngrid]
    y = [U[k][2] for k in 1:ngrid]
    z = [U[k][3] for k in 1:ngrid]

    println("Precomputing evaluation templates at nodes ...")
    Vals = Matrix{Float64}(undef, n, ngrid)
    Grads = Array{NTuple{3,Float64}}(undef, n, ngrid)
    Hess = Array{NTuple{9,Float64}}(undef, n, ngrid) # row-major 3x3
    for (k, u) in enumerate(U)
        for a in 1:n
            v, g, H = monom_eval_grad_hess(u, triples[a])
            Vals[a, k] = v
            Grads[a, k] = g
            Hess[a, k] = H
        end
    end

    # projector entries (constants per node)
    P11 = [1 .- x[k]^2 for k in 1:ngrid]
    P12 = [-x[k] * y[k] for k in 1:ngrid]
    P13 = [-x[k] * z[k] for k in 1:ngrid]
    P22 = [1 .- y[k]^2 for k in 1:ngrid]
    P23 = [-y[k] * z[k] for k in 1:ngrid]
    P33 = [1 .- z[k]^2 for k in 1:ngrid]

    println("Building JuMP model ...")
    model = Model(Ipopt.Optimizer)
    #set_silent(model)
    # SHOW Ipopt output + set useful tolerances
    MOI.set(model, MOI.Silent(), false)                         # ensure not silent
    set_optimizer_attribute(model, "print_level", 5)            # 0–12 (5 is chatty)
    set_optimizer_attribute(model, "tol", 1e-8)
    set_optimizer_attribute(model, "constr_viol_tol", 1e-8)
    set_optimizer_attribute(model, "max_iter", 10_000)
    # set_optimizer_attribute(model, "linear_solver", "mumps")  # optional
    # decision vars: coefficients
    c = @variable(model, [1:n])

    # SO(3) gauge on degree-3 block (if those monomials exist in the basis)
    idx_x3 = get(idx_of, (3, 0, 0), nothing)
    idx_x2y = get(idx_of, (2, 1, 0), nothing)
    idx_xy2 = get(idx_of, (1, 2, 0), nothing)
    if idx_x2y !== nothing
        @constraint(model, c[idx_x2y] == 0.0)
    end
    if idx_xy2 !== nothing
        @constraint(model, c[idx_xy2] == 0.0)
    end
    if idx_x3 !== nothing
        @constraint(model, c[idx_x3] >= 0.0)
    end

    # objective: V = const + c'Qc
    @objective(model, Min, const_term + sum(c[i] * Q[i, j] * c[j] for i in 1:n, j in 1:n))

    # linear expressions for F, ∇F, HessF at each node
    F = @expression(model, [k = 1:ngrid], 0.5 + sum(c[a] * Vals[a, k] for a in 1:n))
    gx = @expression(model, [k = 1:ngrid], sum(c[a] * Grads[a, k][1] for a in 1:n))
    gy = @expression(model, [k = 1:ngrid], sum(c[a] * Grads[a, k][2] for a in 1:n))
    gz = @expression(model, [k = 1:ngrid], sum(c[a] * Grads[a, k][3] for a in 1:n))
    hxx = @expression(model, [k = 1:ngrid], sum(c[a] * Hess[a, k][1] for a in 1:n))
    hxy = @expression(model, [k = 1:ngrid], sum(c[a] * Hess[a, k][2] for a in 1:n))
    hxz = @expression(model, [k = 1:ngrid], sum(c[a] * Hess[a, k][3] for a in 1:n))
    hyy = @expression(model, [k = 1:ngrid], sum(c[a] * Hess[a, k][5] for a in 1:n))
    hyz = @expression(model, [k = 1:ngrid], sum(c[a] * Hess[a, k][6] for a in 1:n))
    hzz = @expression(model, [k = 1:ngrid], sum(c[a] * Hess[a, k][9] for a in 1:n))

    # s = F - u·∇F  (linear)
    s = @expression(model, [k = 1:ngrid], F[k] - (x[k] * gx[k] + y[k] * gy[k] + z[k] * gz[k]))

    # T = H*P  (linear)
    T11 = @expression(model, [k = 1:ngrid], hxx[k] * P11[k] + hxy[k] * P12[k] + hxz[k] * P13[k])
    T12 = @expression(model, [k = 1:ngrid], hxx[k] * P12[k] + hxy[k] * P22[k] + hxz[k] * P23[k])
    T13 = @expression(model, [k = 1:ngrid], hxx[k] * P13[k] + hxy[k] * P23[k] + hxz[k] * P33[k])

    T21 = @expression(model, [k = 1:ngrid], hxy[k] * P11[k] + hyy[k] * P12[k] + hyz[k] * P13[k])
    T22 = @expression(model, [k = 1:ngrid], hxy[k] * P12[k] + hyy[k] * P22[k] + hyz[k] * P23[k])
    T23 = @expression(model, [k = 1:ngrid], hxy[k] * P13[k] + hyy[k] * P23[k] + hyz[k] * P33[k])

    T31 = @expression(model, [k = 1:ngrid], hxz[k] * P11[k] + hyz[k] * P12[k] + hzz[k] * P13[k])
    T32 = @expression(model, [k = 1:ngrid], hxz[k] * P12[k] + hyz[k] * P22[k] + hzz[k] * P23[k])
    T33 = @expression(model, [k = 1:ngrid], hxz[k] * P13[k] + hyz[k] * P23[k] + hzz[k] * P33[k])

    # PHP = P*T  (linear)
    PHP11 = @expression(model, [k = 1:ngrid], P11[k] * T11[k] + P12[k] * T21[k] + P13[k] * T31[k])
    PHP12 = @expression(model, [k = 1:ngrid], P11[k] * T12[k] + P12[k] * T22[k] + P13[k] * T32[k])
    PHP13 = @expression(model, [k = 1:ngrid], P11[k] * T13[k] + P12[k] * T23[k] + P13[k] * T33[k])

    PHP22 = @expression(model, [k = 1:ngrid], P12[k] * T12[k] + P22[k] * T22[k] + P23[k] * T32[k])
    PHP23 = @expression(model, [k = 1:ngrid], P12[k] * T13[k] + P22[k] * T23[k] + P23[k] * T33[k])

    PHP33 = @expression(model, [k = 1:ngrid], P13[k] * T13[k] + P23[k] * T23[k] + P33[k] * T33[k])

    # M = PHP + s*P  (linear)
    M11 = @expression(model, [k = 1:ngrid], PHP11[k] + s[k] * P11[k])
    M12 = @expression(model, [k = 1:ngrid], PHP12[k] + s[k] * P12[k])
    M13 = @expression(model, [k = 1:ngrid], PHP13[k] + s[k] * P13[k])
    M22 = @expression(model, [k = 1:ngrid], PHP22[k] + s[k] * P22[k])
    M23 = @expression(model, [k = 1:ngrid], PHP23[k] + s[k] * P23[k])
    M33 = @expression(model, [k = 1:ngrid], PHP33[k] + s[k] * P33[k])

    # trace(M) and trace(M^2) (trM linear; trM2 quadratic)
    trM = @expression(model, [k = 1:ngrid], M11[k] + M22[k] + M33[k])
    MS11 = @expression(model, [k = 1:ngrid], M11[k]^2 + M12[k]^2 + M13[k]^2)
    MS22 = @expression(model, [k = 1:ngrid], M12[k]^2 + M22[k]^2 + M23[k]^2)
    MS33 = @expression(model, [k = 1:ngrid], M13[k]^2 + M23[k]^2 + M33[k]^2)
    trM2 = @expression(model, [k = 1:ngrid], MS11[k] + MS22[k] + MS33[k])

    # det on tangent plane: (tr^2 - tr(M^2)) / 2  (quadratic)
    det2 = @expression(model, [k = 1:ngrid], 0.5 * (trM[k]^2 - trM2[k]))

    # convexity constraints at nodes
    @constraint(model, [k = 1:ngrid], trM[k] >= eps)
    @constraint(model, [k = 1:ngrid], det2[k] >= eps)

    println("Solving Ipopt...")
    t0 = time()
    optimize!(model)
    println("Ipopt solve took $(time()-t0) s")

    status = termination_status(model)
    println("Status: ", status)

    c_opt = value.(c)
    V_opt = const_term + dot(c_opt, Q * c_opt)
    println("V* ≈ ", V_opt)

    # quick diagnostic on active nodes
    tight_tr = count(k -> value(trM[k]) ≤ eps * (1 + 1e-3), 1:ngrid)
    tight_dt = count(k -> value(det2[k]) ≤ eps * (1 + 1e-3), 1:ngrid)
    println("Active nodes (trace≈ε): $tight_tr / $ngrid")
    println("Active nodes (det≈ε):   $tight_dt / $ngrid")

    return (; d, triples, coeffs=c_opt, V=V_opt)
end

### IO
"""
    save_run(result; d, ngrid, eps, outdir="runs")

Save the optimization result to a timestamped JSON (human readable).
Returns the JSON path. File name encodes key params + objective.
"""
function save_run(result; d::Int, ngrid::Int, eps::Float64, outdir::AbstractString="runs")
    mkpath(outdir)
    ts = Dates.format(Dates.now(), "yyyymmdd-HHMMSS")
    eps_tag = @sprintf("%.0e", eps)
    V_tag = @sprintf("%.6f", result.V)

    # timestamp comes first
    fname = @sprintf("%s_d%d_N%d_eps%s_V%s.json", ts, d, ngrid, eps_tag, V_tag)
    path = joinpath(outdir, fname)

    triples_arr = [[t[1], t[2], t[3]] for t in result.triples]

    meta = Dict(
        "timestamp" => ts,
        "d" => d,
        "ngrid" => ngrid,
        "eps" => eps,
        "V" => result.V,
        "notes" => "constant width 1; concave objective; grid convexity constraints"
    )
    payload = Dict(
        "meta" => meta,
        "triples" => triples_arr,
        "coeffs" => result.coeffs,
    )

    indent = 2
    open(path, "w") do io
        JSON.print(io, payload, indent)
    end
    println("Saved run → $path")
    return path
end
"""
    loaded = load_run(path::AbstractString)

Read a saved JSON and return a NamedTuple with
  d, triples, coeffs, V, meta
so it’s directly compatible with `export_obj`.
"""
function load_run(path::AbstractString)
    data = JSON.parsefile(path)
    triples = [(t[1], t[2], t[3]) for t in data["triples"]]
    meta = data["meta"]
    coeffs = Vector{Float64}(data["coeffs"])
    return (;
        d=Int(meta["d"]),
        triples=triples,
        coeffs=coeffs,
        V=Float64(meta["V"]),
        meta=meta,   # keeps ngrid, eps, timestamp, notes
    )
end

"""
    export_obj_alongside(json_path; nu=240, nv=120)

Loads the JSON, exports an OBJ beside it (same stem), and returns the OBJ path.
"""
function export_obj_alongside(json_path::AbstractString; nu::Int=240, nv::Int=120)
    loaded = load_run(json_path)
    stem = replace(json_path, r"\.json$" => "")
    obj = stem * ".obj"
    export_obj(loaded; nu=nu, nv=nv, filename=obj)
    return obj
end


# ---------- Reconstruct boundary from support function ----------

# Evaluate F(u) and ∇F(u) for the ambient polynomial F(x,y,z) = 0.5 + Σ c_{ijk} x^i y^j z^k
# (reuses your monomial evaluator; assumes u is unit length)
function eval_F_grad(u::NTuple{3,Float64},
    triples::Vector{Tuple{Int,Int,Int}},
    coeffs::Vector{Float64})
    F = 0.5
    gx = 0.0
    gy = 0.0
    gz = 0.0
    @inbounds for a in eachindex(triples)
        c = coeffs[a]
        v, g, _ = monom_eval_grad_hess(u, triples[a])
        F += c * v
        gx += c * g[1]
        gy += c * g[2]
        gz += c * g[3]
    end
    return F, (gx, gy, gz)
end

# Map unit direction u to boundary point X(u) = ∇_S h + h u = (I - u uᵀ) ∇F + F u
@inline function boundary_point(u::NTuple{3,Float64},
    triples::Vector{Tuple{Int,Int,Int}},
    coeffs::Vector{Float64})
    F, g = eval_F_grad(u, triples, coeffs)
    ux, uy, uz = u
    gx, gy, gz = g
    # P ∇F = ∇F - (u·∇F) u
    udotg = ux * gx + uy * gy + uz * gz
    tx = gx - udotg * ux
    ty = gy - udotg * uy
    tz = gz - udotg * uz
    # X = P∇F + F u
    return (tx + F * ux, ty + F * uy, tz + F * uz)
end

# Build a UV-sphere triangulation and export as .obj
# nu: samples in φ ∈ [0,2π), nv: samples in θ ∈ [0,π]
function export_obj(result; nu::Int=240, nv::Int=120, filename::String="constant_width.obj")
    triples = result.triples
    coeffs = result.coeffs

    # vertices
    verts = Vector{NTuple{3,Float64}}(undef, nu * nv)
    @inbounds for j in 1:nv
        θ = π * (j - 1) / (nv - 1)                    # 0 .. π
        sθ, cθ = sincos(θ)
        @inbounds for i in 1:nu
            ϕ = 2π * (i - 1) / nu                   # 0 .. 2π (periodic)
            sϕ, cϕ = sincos(ϕ)
            u = (sθ * cϕ, sθ * sϕ, cθ)                # unit direction on S^2
            X = boundary_point(u, triples, coeffs)
            verts[(j-1)*nu+i] = X
        end
    end

    # faces (two triangles per quad), wrap i+1 at seam
    faces = Vector{NTuple{3,Int}}()
    reserve = 2 * (nu) * (nv - 1)
    sizehint!(faces, reserve)
    @inbounds for j in 1:(nv-1)
        row = (j - 1) * nu
        row2 = j * nu
        for i in 1:nu
            i1 = i
            i2 = (i % nu) + 1  # wrap
            v11 = row + i1
            v12 = row + i2
            v21 = row2 + i1
            v22 = row2 + i2
            # triangle 1: v11, v21, v22
            push!(faces, (v11, v21, v22))
            # triangle 2: v11, v22, v12
            push!(faces, (v11, v22, v12))
        end
    end

    # write Wavefront OBJ (vertices only; viewers compute normals)
    open(filename, "w") do io
        println(io, "# constant-width body")
        for v in verts
            @printf(io, "v %.9f %.9f %.9f\n", v[1], v[2], v[3])
        end
        for f in faces
            @printf(io, "f %d %d %d\n", f[1], f[2], f[3])
        end
    end
    println("Wrote $(length(verts)) vertices, $(length(faces)) faces → $filename")
    return filename
end



# ===== Colored PLY export (trace/det/min-eig of tangent operator) =====

# Rebuild the same M(u) used in the solver:
# M = P H P + (F - u·∇F) P, with P = I - u uᵀ, H = ∇²F
@inline function M_entries(u::NTuple{3,Float64},
    triples::Vector{Tuple{Int,Int,Int}},
    coeffs::Vector{Float64})
    # accumulate F, ∇F, ∇²F at u
    F = 0.5
    gx = 0.0
    gy = 0.0
    gz = 0.0
    hxx = 0.0
    hxy = 0.0
    hxz = 0.0
    hyy = 0.0
    hyz = 0.0
    hzz = 0.0
    @inbounds for a in eachindex(triples)
        ca = coeffs[a]
        v, g, H = monom_eval_grad_hess(u, triples[a])
        F += ca * v
        gx += ca * g[1]
        gy += ca * g[2]
        gz += ca * g[3]
        hxx += ca * H[1]
        hxy += ca * H[2]
        hxz += ca * H[3]
        hyy += ca * H[5]
        hyz += ca * H[6]
        hzz += ca * H[9]
    end
    x, y, z = u
    # P = I - uuᵀ
    P11 = 1 - x * x
    P12 = -x * y
    P13 = -x * z
    P22 = 1 - y * y
    P23 = -y * z
    P33 = 1 - z * z
    # T = H * P
    T11 = hxx * P11 + hxy * P12 + hxz * P13
    T12 = hxx * P12 + hxy * P22 + hxz * P23
    T13 = hxx * P13 + hxy * P23 + hxz * P33

    T21 = hxy * P11 + hyy * P12 + hyz * P13
    T22 = hxy * P12 + hyy * P22 + hyz * P23
    T23 = hxy * P13 + hyy * P23 + hyz * P33

    T31 = hxz * P11 + hyz * P12 + hzz * P13
    T32 = hxz * P12 + hyz * P22 + hzz * P23
    T33 = hxz * P13 + hyz * P23 + hzz * P33

    # PHP = P * T
    PHP11 = P11 * T11 + P12 * T21 + P13 * T31
    PHP12 = P11 * T12 + P12 * T22 + P13 * T32
    PHP13 = P11 * T13 + P12 * T23 + P13 * T33

    PHP22 = P12 * T12 + P22 * T22 + P23 * T32
    PHP23 = P12 * T13 + P22 * T23 + P23 * T33

    PHP33 = P13 * T13 + P23 * T23 + P33 * T33

    s = F - (x * gx + y * gy + z * gz)

    # M = PHP + s P  (3x3; rank-2 on tangent plane)
    M11 = PHP11 + s * P11
    M12 = PHP12 + s * P12
    M13 = PHP13 + s * P13
    M22 = PHP22 + s * P22
    M23 = PHP23 + s * P23
    M33 = PHP33 + s * P33

    # trace and tangent determinant
    trM = M11 + M22 + M33
    MS11 = M11 * M11 + M12 * M12 + M13 * M13
    MS22 = M12 * M12 + M22 * M22 + M23 * M23
    MS33 = M13 * M13 + M23 * M23 + M33 * M33
    trM2 = MS11 + MS22 + MS33
    det2 = 0.5 * (trM * trM - trM2)

    return (M11, M12, M13, M22, M23, M33), trM, det2
end

# min tangent eigenvalue from trace & det of the 2x2 tangent block
@inline function min_tangent_eig(trM::Float64, det2::Float64)
    # eigenvalues λ1,λ2 satisfy λ1+λ2=trM, λ1λ2=det2
    disc = max(0.0, trM * trM - 4 * det2)
    return 0.5 * (trM - sqrt(disc))
end

# Simple scalar→RGB colormap (blue→cyan→green→yellow→red)
@inline function turboish(x::Float64)
    t = clamp(x, 0.0, 1.0)
    # piecewise linear over 5 anchors
    anchors = ((0.0, (0, 37, 139)),   # deep blue
        (0.25, (24, 160, 254)),   # cyan
        (0.50, (31, 206, 99)),   # green
        (0.75, (255, 210, 30)),  # yellow
        (1.0, (180, 29, 34)))   # red
    # find segment
    if t <= 0.25
        α = t / 0.25
        c0 = anchors[1][2]
        c1 = anchors[2][2]
    elseif t <= 0.50
        α = (t - 0.25) / 0.25
        c0 = anchors[2][2]
        c1 = anchors[3][2]
    elseif t <= 0.75
        α = (t - 0.50) / 0.25
        c0 = anchors[3][2]
        c1 = anchors[4][2]
    else
        α = (t - 0.75) / 0.25
        c0 = anchors[4][2]
        c1 = anchors[5][2]
    end
    r = round(Int, (1 - α) * c0[1] + α * c1[1])
    g = round(Int, (1 - α) * c0[2] + α * c1[2])
    b = round(Int, (1 - α) * c0[3] + α * c1[3])
    return (r, g, b)
end

"""
export_ply_colored(result; nu=240, nv=120, metric=:min_eig, eps=1e-4, filename="cw_color.ply")

metric ∈ (:min_eig, :trace, :det) controls per-vertex coloring.
- :min_eig — smaller tangent eigenvalue (sensitive to convexity slack)
- :trace   — sum of tangent eigenvalues
- :det     — product of tangent eigenvalues (Gaussian curvature of radii)
"""
function export_ply_colored(result; nu::Int=240, nv::Int=120,
    metric::Symbol=:min_eig, eps::Float64=1e-4,
    filename::String="cw_color.ply")
    triples = result.triples
    coeffs = result.coeffs

    # build UV grid on S^2
    verts = Vector{NTuple{3,Float64}}(undef, nu * nv)
    vals = Vector{Float64}(undef, nu * nv)  # metric value per vertex
    @inbounds for j in 1:nv
        θ = π * (j - 1) / (nv - 1)
        sθ, cθ = sincos(θ)
        for i in 1:nu
            ϕ = 2π * (i - 1) / nu
            sϕ, cϕ = sincos(ϕ)
            u = (sθ * cϕ, sθ * sϕ, cθ)
            X = boundary_point(u, triples, coeffs)
            (M11, M12, M13, M22, M23, M33), trM, det2 = M_entries(u, triples, coeffs)

            v = metric === :trace ? trM :
                metric === :det ? det2 :
                metric === :min_eig ? min_tangent_eig(trM, det2) :
                error("metric must be :min_eig, :trace, or :det")

            idx = (j - 1) * nu + i
            verts[idx] = X
            vals[idx] = v
        end
    end

    # normalize metric to [0,1] for colors (robust: clip to [q1,q99])
    sorted = sort(vals)
    q1 = sorted[clamp(Int(round(0.01 * length(sorted))), 1, length(sorted))]
    q99 = sorted[clamp(Int(round(0.99 * length(sorted))), 1, length(sorted))]
    lo = min(q1, q99)
    hi = max(q1, q99)
    span = max(1e-12, hi - lo)
    colors = Vector{NTuple{3,UInt8}}(undef, length(vals))
    @inbounds for k in eachindex(vals)
        t = (vals[k] - lo) / span
        r, g, b = turboish(t)
        colors[k] = (UInt8(r), UInt8(g), UInt8(b))
    end

    # faces (two triangles per quad), wrap i+1 at seam
    faces = Vector{NTuple{3,Int}}()
    sizehint!(faces, 2 * (nu) * (nv - 1))
    @inbounds for j in 1:(nv-1)
        row = (j - 1) * nu
        row2 = j * nu
        for i in 1:nu
            i2 = (i % nu) + 1
            v11 = row + i
            v12 = row + i2
            v21 = row2 + i
            v22 = row2 + i2
            push!(faces, (v11, v21, v22))
            push!(faces, (v11, v22, v12))
        end
    end

    # write ASCII PLY with per-vertex RGB
    open(filename, "w") do io
        @printf(io, "ply\nformat ascii 1.0\n")
        @printf(io, "element vertex %d\n", length(verts))
        println(io, "property float x")
        println(io, "property float y")
        println(io, "property float z")
        println(io, "property uchar red")
        println(io, "property uchar green")
        println(io, "property uchar blue")
        @printf(io, "element face %d\n", length(faces))
        println(io, "property list uchar int vertex_indices")
        println(io, "end_header")
        # vertices with colors
        for k in eachindex(verts)
            v = verts[k]
            c = colors[k]
            @printf(io, "%.9f %.9f %.9f %d %d %d\n", v[1], v[2], v[3], c[1], c[2], c[3])
        end
        # faces
        for f in faces
            @printf(io, "3 %d %d %d\n", f[1] - 1, f[2] - 1, f[3] - 1) # 0-based indices for PLY
        end
    end
    println("Wrote colored PLY → $filename")
    @printf("Color scale anchored to metric∈[%.3g, %.3g] (1%%–99%% quantiles)\n", lo, hi)
    return filename
end
########################
# SOS convexity on S^2 #
########################

# Build polynomial F(u)=0.5 + Σ c_a * u1^i u2^j u3^k symbolically
function poly_F(triples::Vector{Tuple{Int,Int,Int}}, cvars, u1, u2, u3)
    F = 0.5
    @inbounds for a in eachindex(triples)
        i, j, k = triples[a]
        F += cvars[a] * (u1^i) * (u2^j) * (u3^k)
    end
    return F
end

# Tangent convexity polynomial r(u,v) = vᵀ [P H P + (F - u⋅∇F) P] v
# with P = I - u uᵀ, H = ∇²F(u) (all symbolic in (u,v))
function tangent_r(triples, cvars; u1, u2, u3, v1, v2, v3)
    # F(u)
    F = poly_F(triples, cvars, u1, u2, u3)

    # grad F
    Fu1 = differentiate(F, u1)
    Fu2 = differentiate(F, u2)
    Fu3 = differentiate(F, u3)

    # Hessian entries
    F11 = differentiate(Fu1, u1)
    F12 = differentiate(Fu1, u2)
    F13 = differentiate(Fu1, u3)
    F22 = differentiate(Fu2, u2)
    F23 = differentiate(Fu2, u3)
    F33 = differentiate(Fu3, u3)

    # P = I - u uᵀ
    P11 = 1 - u1 * u1
    P12 = -u1 * u2
    P13 = -u1 * u3
    P22 = 1 - u2 * u2
    P23 = -u2 * u3
    P33 = 1 - u3 * u3

    # H*P
    T11 = F11 * P11 + F12 * P12 + F13 * P13
    T12 = F11 * P12 + F12 * P22 + F13 * P23
    T13 = F11 * P13 + F12 * P23 + F13 * P33

    T21 = F12 * P11 + F22 * P12 + F23 * P13
    T22 = F12 * P12 + F22 * P22 + F23 * P23
    T23 = F12 * P13 + F22 * P23 + F23 * P33

    T31 = F13 * P11 + F23 * P12 + F33 * P13
    T32 = F13 * P12 + F23 * P22 + F33 * P23
    T33 = F13 * P13 + F23 * P23 + F33 * P33

    # PHP
    PHP11 = P11 * T11 + P12 * T21 + P13 * T31
    PHP12 = P11 * T12 + P12 * T22 + P13 * T32
    PHP13 = P11 * T13 + P12 * T23 + P13 * T33
    PHP22 = P12 * T12 + P22 * T22 + P23 * T32
    PHP23 = P12 * T13 + P22 * T23 + P23 * T33
    PHP33 = P13 * T13 + P23 * T23 + P33 * T33

    # s = F - u⋅∇F
    s = F - (u1 * Fu1 + u2 * Fu2 + u3 * Fu3)

    # M = PHP + s P
    M11 = PHP11 + s * P11
    M12 = PHP12 + s * P12
    M13 = PHP13 + s * P13
    M22 = PHP22 + s * P22
    M23 = PHP23 + s * P23
    M33 = PHP33 + s * P33

    # r(u,v) = vᵀ M v
    r = v1 * (M11 * v1 + M12 * v2 + M13 * v3) +
        v2 * (M12 * v1 + M22 * v2 + M23 * v3) +
        v3 * (M13 * v1 + M23 * v2 + M33 * v3)
    return r
end

# SCS-based SOS model helper (tune tolerances here if needed)
function _sos_model()
    SOSModel(optimizer_with_attributes(
        SCS.Optimizer,
        "verbose" => 1,                 # print every iteration block
        "eps_abs" => 1e-6,
        "eps_rel" => 1e-6,
        "max_iters" => 300_000,
        "acceleration_lookback" => 20,
        "scale" => 1.0,
        "log_csv_filename" => "scs_log.csv",  # write progress to CSV
        # "write_data_filename" => "scs_problem.json"  # optional: dump problem
    ))
end

"""
sos_certify_convexity(result; eps=1e-6, maxdegree=nothing)

Given `result` from your grid solver (fields: `triples`, `coeffs`),
attempt an SOS certificate that r(u,v) ≥ eps on S = {||u||=||v||=1, u⋅v=0}.

Returns (certified::Bool, eps::Float64).
"""
function sos_certify_convexity(result; eps::Float64=1e-6, maxdegree::Union{Nothing,Int}=nothing)
    triples = result.triples
    n = length(triples)

    @polyvar u1 u2 u3 v1 v2 v3

    model = _sos_model()

    # decision vars for coefficients, immediately pinned to your numerical solution
    c = @variable(model, [1:n])
    for i in 1:n
        @constraint(model, c[i] == result.coeffs[i])
    end

    # build r(u,v)
    r = tangent_r(triples, c; u1=u1, u2=u2, u3=u3, v1=v1, v2=v2, v3=v3)

    # domain S: two unit spheres + orthogonality
    S = @set (u1^2 + u2^2 + u3^2) == 1 &&
             (v1^2 + v2^2 + v3^2) == 1 &&
             (u1 * v1 + u2 * v2 + u3 * v3) == 0

    # choose an SOS degree for the multipliers
    if maxdegree === nothing
        d = maximum(i + j + k for (i, j, k) in triples)   # your truncation degree
        maxdegree = 2d                               # start here; increase if needed
    end

    # r - eps >= 0 on S (Schmüdgen/Putinar-style certificate on equality-defined set)
    @constraint(model, r - eps >= 0, domain = S, maxdegree = maxdegree)

    @objective(model, Min, 0.0)  # feasibility only
    println("Solving SCS for SOS certificate (maxdegree=$maxdegree, eps=$eps)...")
    t0 = time()
    optimize!(model)
    println("SCS solve took $(time()-t0) s")

    ok = termination_status(model) in (:OPTIMAL, :FEASIBLE_POINT, :NEAR_OPTIMAL)
    return (ok, eps)
end

"""
find_feasible_sos(d; eps=1e-6, maxdegree=nothing)

Search for *some* convex constant-width body at degree d using SOS constraints only
(no volume minimization). Returns (triples, coeffs) if feasible.
"""
function find_feasible_sos(d::Int; eps::Float64=1e-6, maxdegree::Union{Nothing,Int}=nothing)
    @assert isodd(d) && d ≥ 3
    triples, idx_of, _ = build_basis(d)
    n = length(triples)

    @polyvar u1 u2 u3 v1 v2 v3
    model = _sos_model()

    # decision: coefficients of odd-degree monomials
    c = @variable(model, [1:n])

    # SO(3) gauge in the monomial basis (same as before)
    for t in [(2, 1, 0), (1, 2, 0)]
        if haskey(idx_of, t)
            @constraint(model, c[idx_of[t]] == 0.0)
        end
    end
    if haskey(idx_of, (3, 0, 0))
        @constraint(model, c[idx_of[(3, 0, 0)]] >= 0.0)
    end

    # convexity
    r = tangent_r(triples, c; u1=u1, u2=u2, u3=u3, v1=v1, v2=v2, v3=v3)
    S = @set (u1^2 + u2^2 + u3^2) == 1 &&
             (v1^2 + v2^2 + v3^2) == 1 &&
             (u1 * v1 + u2 * v2 + u3 * v3) == 0

    if maxdegree === nothing
        maxdegree = 2d
    end
    @constraint(model, r - eps >= 0, domain = S, maxdegree = maxdegree)

    @objective(model, Min, 0.0)
    println("Solving SCS for feasible SOS (maxdegree=$maxdegree, eps=$eps)...")
    t0 = time()
    optimize!(model)
    println("SCS solve took $(time()-t0) s")

    status = termination_status(model)
    if !(status in (:OPTIMAL, :FEASIBLE_POINT, :NEAR_OPTIMAL))
        error("SOS feasibility failed (status=$status). Try increasing `maxdegree` or relaxing eps.")
    end

    coeffs = value.(c)
    return (triples, coeffs)
end


###############################
# Scalar SOS on the sphere    #
# q(u) = tr(M(u)), p(u)=det_t #
###############################
# F(u)=0.5 + Σ c_a u1^i u2^j u3^k
function poly_F_u(triples::Vector{Tuple{Int,Int,Int}}, cvars, u1, u2, u3)
    F = 0.5
    @inbounds for a in eachindex(triples)
        i, j, k = triples[a]
        F += cvars[a] * (u1^i) * (u2^j) * (u3^k)
    end
    return F
end

# Build tr(M(u)) and det_tangent(M(u)) (u-only)
function tr_det_polys(triples, cvars; u1, u2, u3)
    F = poly_F_u(triples, cvars, u1, u2, u3)
    Fu1 = differentiate(F, u1)
    Fu2 = differentiate(F, u2)
    Fu3 = differentiate(F, u3)

    F11 = differentiate(Fu1, u1)
    F12 = differentiate(Fu1, u2)
    F13 = differentiate(Fu1, u3)
    F22 = differentiate(Fu2, u2)
    F23 = differentiate(Fu2, u3)
    F33 = differentiate(Fu3, u3)

    P11 = 1 - u1 * u1
    P12 = -u1 * u2
    P13 = -u1 * u3
    P22 = 1 - u2 * u2
    P23 = -u2 * u3
    P33 = 1 - u3 * u3

    T11 = F11 * P11 + F12 * P12 + F13 * P13
    T12 = F11 * P12 + F12 * P22 + F13 * P23
    T13 = F11 * P13 + F12 * P23 + F13 * P33

    T21 = F12 * P11 + F22 * P12 + F23 * P13
    T22 = F12 * P12 + F22 * P22 + F23 * P23
    T23 = F12 * P13 + F22 * P23 + F23 * P33

    T31 = F13 * P11 + F23 * P12 + F33 * P13
    T32 = F13 * P12 + F23 * P22 + F33 * P23
    T33 = F13 * P13 + F23 * P23 + F33 * P33

    PHP11 = P11 * T11 + P12 * T21 + P13 * T31
    PHP12 = P11 * T12 + P12 * T22 + P13 * T32
    PHP13 = P11 * T13 + P12 * T23 + P13 * T33
    PHP22 = P12 * T12 + P22 * T22 + P23 * T32
    PHP23 = P12 * T13 + P22 * T23 + P23 * T33
    PHP33 = P13 * T13 + P23 * T23 + P33 * T33

    s = F - (u1 * Fu1 + u2 * Fu2 + u3 * Fu3)

    M11 = PHP11 + s * P11
    M12 = PHP12 + s * P12
    M13 = PHP13 + s * P13
    M22 = PHP22 + s * P22
    M23 = PHP23 + s * P23
    M33 = PHP33 + s * P33

    trM = M11 + M22 + M33
    MS11 = M11 * M11 + M12 * M12 + M13 * M13
    MS22 = M12 * M12 + M22 * M22 + M23 * M23
    MS33 = M13 * M13 + M23 * M23 + M33 * M33
    trM2 = MS11 + MS22 + MS33
    det_t = 0.5 * (trM^2 - trM2)
    return trM, det_t
end
function _sos_model_scalar(; csv::String="scs_ball_scalar.csv", verbose::Bool=true)
    attrs = Any[
        "max_iters"=>300_000,
        "eps_abs"=>1e-6,
        "eps_rel"=>1e-6,
        "verbose"=>verbose ? 1 : 0,
        "log_csv_filename"=>csv,
    ]
    return SOSModel(optimizer_with_attributes(SCS.Optimizer, attrs...))
end
# helper: small even
_even(n) = iseven(n) ? n : n + 1

"""
Certify tr(M(u)) ≥ eps_tr on the **unit ball** via domain=@set 1 - ||u||^2 ≥ 0.
"""
function sos_certify_trace_on_ball(result; eps_tr::Float64=2e-5, deg_tr::Union{Nothing,Int}=nothing)
    triples = result.triples
    n = length(triples)
    @polyvar u1 u2 u3
    model = _sos_model_scalar(csv="scs_trace_ball.csv", verbose=true)
    MOI.set(model, MOI.Silent(), false)

    c = @variable(model, [1:n])
    @constraint(model, c .== result.coeffs)
    trM, _ = tr_det_polys(triples, c; u1=u1, u2=u2, u3=u3)

    # degree budget
    Dq = _even(maximum(sum(exponents(m)) for m in monomials(trM)))
    deg_tr === nothing || (Dq = _even(deg_tr))

    B = @set 1 - (u1^2 + u2^2 + u3^2) >= 0
    @constraint(model, trM - eps_tr >= 0, domain = B, maxdegree = Dq)

    println("SCS: trace on ball… maxdegree=$(Dq), eps_tr=$(eps_tr)")
    optimize!(model)
    return termination_status(model) in (:OPTIMAL, :FEASIBLE_POINT, :NEAR_OPTIMAL)
end

"""
Certify det_t(M(u)) ≥ eps_det on the **unit ball** via domain=@set 1 - ||u||^2 ≥ 0.
"""
function sos_certify_det_on_ball(result; eps_det::Float64=2e-5, deg_det::Union{Nothing,Int}=nothing)
    triples = result.triples
    n = length(triples)
    @polyvar u1 u2 u3
    model = _sos_model_scalar(csv="scs_det_ball.csv", verbose=true)
    MOI.set(model, MOI.Silent(), false)

    c = @variable(model, [1:n])
    @constraint(model, c .== result.coeffs)
    _, det_t = tr_det_polys(triples, c; u1=u1, u2=u2, u3=u3)

    Dp = _even(maximum(sum(exponents(m)) for m in monomials(det_t)))
    deg_det === nothing || (Dp = _even(deg_det))

    B = @set 1 - (u1^2 + u2^2 + u3^2) >= 0
    @constraint(model, det_t - eps_det >= 0, domain = B, maxdegree = Dp)

    println("SCS: det on ball… maxdegree=$(Dp), eps_det=$(eps_det)")
    optimize!(model)
    return termination_status(model) in (:OPTIMAL, :FEASIBLE_POINT, :NEAR_OPTIMAL)
end

"""
Joint certificate (trace & det) on the **unit ball**.
"""
function sos_certify_convexity_on_ball(result; eps_tr::Float64=2e-5, eps_det::Float64=2e-5,
    deg_tr::Union{Nothing,Int}=nothing,
    deg_det::Union{Nothing,Int}=nothing)
    triples = result.triples
    n = length(triples)
    @polyvar u1 u2 u3
    model = _sos_model_scalar(csv="scs_joint_ball.csv", verbose=true)
    MOI.set(model, MOI.Silent(), false)

    c = @variable(model, [1:n])
    @constraint(model, c .== result.coeffs)
    trM, det_t = tr_det_polys(triples, c; u1=u1, u2=u2, u3=u3)

    Dq = _even(maximum(sum(exponents(m)) for m in monomials(trM)))
    Dp = _even(maximum(sum(exponents(m)) for m in monomials(det_t)))
    deg_tr === nothing || (Dq = _even(deg_tr))
    deg_det === nothing || (Dp = _even(deg_det))

    B = @set 1 - (u1^2 + u2^2 + u3^2) >= 0
    @constraint(model, trM - eps_tr >= 0, domain = B, maxdegree = Dq)
    @constraint(model, det_t - eps_det >= 0, domain = B, maxdegree = Dp)

    println("SCS: joint on ball… maxdegree(tr)=$(Dq), maxdegree(det)=$(Dp), eps_tr=$(eps_tr), eps_det=$(eps_det)")
    optimize!(model)
    st = termination_status(model)
    return st in (:OPTIMAL, :FEASIBLE_POINT, :NEAR_OPTIMAL)
end


####################

# ---- Run small case ----

params = Dict(
    :d => 13,    # polynomial degree (odd, ≥3)
    :ngrid => 1_000,   # grid size per dimension (200→40,000 pts)
    :eps => 1e-6,      # strictness of convexity constraints 
)
#result = solve_min_volume(**params)
result = solve_min_volume(params[:d]; ngrid=params[:ngrid], eps=params[:eps])
savepath = save_run(result; d=params[:d], ngrid=params[:ngrid], eps=params[:eps])
# export OBJ right away
obj_path = export_obj_alongside(savepath; nu=600, nv=350)
println("Open in MeshLab/Blender: $obj_path")

# ok_tr  = sos_certify_trace_on_ball(result; eps_tr=2e-5)          # small & fast
# ok_det = sos_certify_det_on_ball(result;  eps_det=2e-5)          # moderate
# println("trace on ball? ", ok_tr, " | det on ball? ", ok_det)

# ok = sos_certify_convexity_on_ball(result; eps_tr=2e-5, eps_det=2e-5)
# println("joint certificate on ball? ", ok)


# result = solve_min_volume(5; ngrid=100, eps=2e-5)
# ok, asked_eps = sos_certify_convexity(result; eps=1e-5, maxdegree=24)
# println("SOS convexity certified? ", ok)

#obj_path = export_obj(result; nu=4 * 240, nv=4 * 120, filename="constant_width_d5.obj")
# ply1 = export_ply_colored(result; nu=240, nv=120, metric=:min_eig, filename="cw_min_eig.ply")
# ply2 = export_ply_colored(result; metric=:trace, filename="cw_trace.ply")
# ply3 = export_ply_colored(result; metric=:det,   filename="cw_det.ply")

#println("Open this in MeshLab or Blender: $obj_path")
println("Done.")
