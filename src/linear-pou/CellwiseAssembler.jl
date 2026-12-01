using Gridap.CellData

function build_pou_cellwise_objects(𝐀ₕ, f, weight, spaces, model, RT_order, measure)
  Ω = Triangulation(model)
  𝐀ₕ = 𝐀ₕ isa Function ? CellField(𝐀ₕ, Ω) : 𝐀ₕ
  if isnothing(measure)
    measure = Measure(Ω, 2 * RT_order + 3)
  end
  Qₕ = CellData.get_cell_quadrature(measure)
  dvp = get_trial_fe_basis(spaces.L²_space)
  duRT = get_fe_basis(spaces.RT_space)
  dvRT = get_trial_fe_basis(spaces.RT_space)
  hats = _get_hat_functions_on_cells(model)
  ncells = num_cells(model)
  mass = Matrix{Any}(undef, ncells, 3)
  mixed = Matrix{Any}(undef, ncells, 3)
  Ah2 = Matrix{Float64}(undef, ncells, 3)
  for i = 1:3
    ψ = _get_hat_function_cellfield(i, hats, model)
    mass[:, i] = parallel_smart_collect(∫(ψ * (weight ⋅ duRT ⋅ dvRT)) * Qₕ)
    mixed[:, i] = parallel_smart_collect(∫((∇ ⋅ (ψ * duRT)) * dvp) * Qₕ)
    Ah2[:, i] = parallel_smart_collect(∫(ψ * weight * (𝐀ₕ ⊙ 𝐀ₕ)) * Qₕ)
  end
  RHS_RT, RHS_L² = _build_patch_RHS_vectors(𝐀ₕ, f, model, weight, dvRT, dvp, Qₕ)
  Λ = _build_lagange_row(dvp, Qₕ)
  (; cell_mass_mats=mass, cell_mixed_mats=mixed, cell_RHS_RTs=RHS_RT,
    cell_RHS_L²s=RHS_L², cell_Λ_vecs=Λ, cell_Ah2_diags=Ah2)
end
