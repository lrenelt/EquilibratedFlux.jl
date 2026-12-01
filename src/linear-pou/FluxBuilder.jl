using Gridap.FESpaces: interpolate

"""
    build_pou_equilibrated_flux(Ah, f, model, RT_order;
                                measure=nothing, weight=1.0, return_contributions=false)

Solve the hat-weighted linear patch problems with local unknowns in RT of
order `RT_order`. `Ah` is the target flux (for Poisson, `-∇(uh)`).
The returned flux is the sum of the products of the patch solutions and their
hat functions, represented in RT of order `RT_order + 1`. The divergence
constraint is enforced against discontinuous polynomials of degree `RT_order`.
For interior patches, the source and `Ah` must satisfy the discrete patch
compatibility condition using the supplied quadrature.

If requested, also return the patch contributions
`0.5 * ∫(weight * ψ * |τ - Ah|²)`. `weight` is a positive scalar
weight. The reconstruction currently interpolates each patch product over
the whole mesh, so its cost grows with both the number of cells and patches.
"""
function build_pou_equilibrated_flux(𝐀ₕ, f, model, RT_order;
    measure=nothing, weight=1.0, return_contributions=false)
  topo = get_grid_topology(model)
  @assert all(p -> p == TRI, get_polytopes(topo)) "Only triangular meshes are supported."
  patches, metadata = create_patches(model, RT_order)
  spaces = build_global_spaces(model, RT_order)
  co = build_pou_cellwise_objects(𝐀ₕ, f, weight, spaces, model, RT_order, measure)
  output_space = build_global_spaces(model, RT_order + 1).RT_space
  hat_space = FESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity=:H1)
  hat_cell_dofs = get_cell_dof_ids(hat_space)
  linalg = instantiate_linalg(RT_order, 2, metadata)
  dm_RT = DOFManager(spaces.RT_space)
  dm_L² = DOFManager(spaces.L²_space)
  σ_gl = zero(output_space)
  η = return_contributions ? zeros(length(patches)) : nothing

  for (patchid, patch) in enumerate(patches)
    data = patch.data
    update_patch_dofs!(dm_RT, data)
    update_patch_dofs!(dm_L², data)
    matrix_scatter_pou!(linalg.M, co.cell_mass_mats, dm_RT, dm_RT, data)
    matrix_scatter_pou!(linalg.B, co.cell_mixed_mats, dm_L², dm_RT, data)
    vector_scatter!(linalg.RHS_RT, co.cell_RHS_RTs, dm_RT, data)
    vector_scatter!(linalg.RHS_L², co.cell_RHS_L²s, dm_L², data)
    single_vector_scatter!(linalg.Λ, co.cell_Λ_vecs, dm_L², data)

    nRT = count_free_dofs(dm_RT)
    nL² = count_free_dofs(dm_L²)
    ndofs = nRT + nL²
    setup_patch_system!(linalg.A, linalg.RHS, linalg, dm_RT, dm_L²)
    if patch isa InteriorPatch
      rhs_div = @view linalg.RHS_L²[1:nL²]
      abs(sum(rhs_div)) <= 1e-10 * max(sum(abs, rhs_div), 1.0) ||
        error("Incompatible divergence constraint on interior patch $patchid; use consistent primal and patch quadrature.")
      add_lagrange!(linalg.A, dm_RT, dm_L², linalg.Λ)
      ndofs += 1
    end
    solve_patch!(linalg, ndofs)

    τ = zero(spaces.RT_space)
    scatter_to_global_σ!(τ.free_values, dm_RT, linalg.σ_loc, nRT)
    ψ = zero(hat_space)
    ψ.free_values[hat_cell_dofs[data.patch_cell_ids[1]][data.node_to_offsets[1]]] = 1
    σ_gl.free_values .+= interpolate(ψ * τ, output_space).free_values

    if !isnothing(η)
      τRT = @view linalg.σ_loc[1:nRT]
      M = @view linalg.M[1:nRT, 1:nRT]
      rhs = @view linalg.RHS_RT[1:nRT]
      η[patchid] = 0.5 * dot(τRT, M * τRT) - dot(τRT, rhs) +
        0.5 * patch_hat_Ah2_contribution(data, co.cell_Ah2_diags)
    end
  end
  return return_contributions ? (η, σ_gl) : σ_gl
end
