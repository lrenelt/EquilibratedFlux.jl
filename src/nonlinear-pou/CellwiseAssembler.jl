using Gridap.CellData

# Hardcoded for triangles
global nodes_per_cell = 3

"""
    _build_linearized_A11_block(a_i, model, duRT, dvRT, Qₕ)
  
  Assembles the linearized upper left block (ψ⋅A*(σ),τ) of the saddle-point system with linearization
  A*(σ) ≈ a0⋅σ where a0 is a given initial approximation to a*(σ)
"""
function _build_initial_A11_block(a0, model, duRT, dvRT, Qₕ)
  hat_fns_on_cells = _get_hat_functions_on_cells(model)
  A11_form(ψ) = ∫(ψ * a0 * duRT ⋅ dvRT) * Qₕ
  cur_num_cells = num_cells(model)
  cell_A11_mats = Matrix{Any}(undef, cur_num_cells, nodes_per_cell)
  for i = 1:nodes_per_cell
    ψᵢ = _get_hat_function_cellfield(i, hat_fns_on_cells, model)
    cell_A11 = A11_form(ψᵢ)
    cell_A11_mats[:, i] = parallel_smart_collect(cell_A11)
  end
  cell_A11_mats
end

"""
    _build_pou_divergence_block(duRT, dvp, Qₕ)
  
  Assembles the partition-of-unity divergence block (∇⋅(ψ⋅σ), q)
"""
function _build_pou_divergence_block(duRT, dvp, model, Qₕ)
  hat_fns_on_cells = _get_hat_functions_on_cells(model)
  A21_form(ψ) = ∫((∇ ⋅ (ψ * duRT)) * dvp) * Qₕ
  cur_num_cells = num_cells(model)
  cell_A21_mats = Matrix{Any}(undef, cur_num_cells, nodes_per_cell)
  for i = 1:nodes_per_cell
    ψᵢ = _get_hat_function_cellfield(i, hat_fns_on_cells, model)
    cell_A21 = A21_form(ψᵢ)
    cell_A21_mats[:, i] = parallel_smart_collect(cell_A21)
  end
  cell_A21_mats
end

"""
Build the weighted moment matrices W[l], l=1,...,d+1 (local vertices of the
reference simplex), with

    W[l][k,j] = ℓ_k( λ_l * ϕ_j )

where ℓ_k are the moment-based RT dofs, ϕ_j the RT reference basis functions,
and λ_l the P1 barycentric coordinate of local vertex l.
"""
function _build_pou_weighted_moment_matrices(reffe_rt::ReferenceFE)
    dof_basis = get_dof_basis(reffe_rt)
    shapefuns = get_shapefuns(reffe_rt)
    polytope  = get_polytope(reffe_rt)
    @assert polytope === TRI "Only verified for simplicial meshes"
    
    reffe_p1  = LagrangianRefFE(Float64, polytope, 1)
    ψ         = get_shapefuns(reffe_p1)
    nverts    = length(ψ)

    W = Vector{Matrix{Float64}}(undef, nverts)
    for i in 1:nverts
        W[i] = evaluate(dof_basis, ψ[i] .* shapefuns)
    end
    return W
end

"""
    build_all_cellwise_objects(𝐀ₕ, f, weight, spaces, model, RT_order, measure)
  
  Assembles all cellwise matrices / vectors in the patchwise saddle-point system
"""
function build_all_nonlinear_cellwise_objects(𝐀ₕ, f, weight, spaces, model, RT_order, measure)
  Tₕ = Triangulation(model)
  if isnothing(measure)
    measure = Measure(Tₕ, 2 * RT_order + 2)
  end
  Qₕ = CellData.get_cell_quadrature(measure)
  
  # get the trial and test functions
  dvp = get_trial_fe_basis(spaces.L²_space)
  duRT = get_fe_basis(spaces.RT_space)
  dvRT = get_trial_fe_basis(spaces.RT_space)

  # local assembly
  a0 = 1.0 # initial effective diffusivity # TODO: make this a parameter
  cell_mass_mats = _build_initial_A11_block(a0, model, duRT, dvRT, Qₕ)
  cell_mixed_mats = _build_pou_divergence_block(duRT, dvp, model, Qₕ)
  cell_RHS_RTs, cell_RHS_L²s = _build_patch_RHS_vectors(𝐀ₕ, f, model, weight, dvRT, dvp, Qₕ)
  cell_Λ_vecs = _build_lagange_row(dvp, Qₕ)

  reffe_W_mats = _build_pou_weighted_moment_matrices(
    ReferenceFE(TRI, raviart_thomas, Float64, RT_order)
  )

  (; cell_mass_mats, cell_Λ_vecs, cell_mixed_mats, cell_RHS_RTs, cell_RHS_L²s, reffe_W_mats,
    model, duRT, dvRT, Qₕ)
end
