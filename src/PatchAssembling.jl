"""
    matrix_scatter!(patch_mat, cell_mats, dm_col, dm_row, patch_data)

  Scatter cell based matrices into a patch matrix.
"""
function matrix_scatter!(patch_mat, cell_mats, dm_col, dm_row, patch_data)
  fill!(patch_mat, 0)
  for cellid in patch_data.patch_cell_ids
    update_cell_local_dofs!(dm_row, cellid)
    update_cell_local_dofs!(dm_col, cellid)
    cell_mat = cell_mats[cellid]
    for i in axes(cell_mat, 1)
      for j in axes(cell_mat, 2)
        patch_mat[dm_row.cell_dofs_loc[i], dm_col.cell_dofs_loc[j]] += cell_mat[i, j]
      end
    end
  end
end

function matrix_scatter_pou!(patch_mat, cell_mats, dm_col, dm_row, patch_data)
  fill!(patch_mat, 0)
  for (n, cellid) in enumerate(patch_data.patch_cell_ids)
    update_cell_local_dofs!(dm_row, cellid)
    update_cell_local_dofs!(dm_col, cellid)
    cell_mat = cell_mats[cellid, patch_data.node_to_offsets[n]]
    for i in axes(cell_mat, 1), j in axes(cell_mat, 2)
      patch_mat[dm_row.cell_dofs_loc[i], dm_col.cell_dofs_loc[j]] += cell_mat[i, j]
    end
  end
end

"""
    single_vector_scatter!(patch_vec, cell_vecs, dm, patch_data)
"""
function single_vector_scatter!(patch_vec, cell_vecs, dm, patch_data)
  fill!(patch_vec, 0)
  for cellid in patch_data.patch_cell_ids
    update_cell_local_dofs!(dm, cellid)
    cell_vec = cell_vecs[cellid]
    for i in axes(cell_vec, 1)
      patch_vec[dm.cell_dofs_loc[i]] += cell_vec[i]
    end
  end
end

"""
    vector_scatter!(patch_vec, cell_vecs, dm, patch_data)
"""
function vector_scatter!(patch_vec, cell_vecs, dm, patch_data)
  fill!(patch_vec, 0)
  node_to_offsets = patch_data.node_to_offsets
  for (i, cellid) in enumerate(patch_data.patch_cell_ids)
    cell_vec_all_nodes = @view cell_vecs[cellid, :]
    offset = node_to_offsets[i]
    update_cell_local_dofs!(dm, cellid)
    cell_vec = cell_vec_all_nodes[offset]
    for i in axes(cell_vec, 1)
      patch_vec[dm.cell_dofs_loc[i]] += cell_vec[i]
    end
  end
end

"""
    scatter_to_global_σ!(σ_gl, dm_RT, σ_patch, n_free_dofs_RT)

  Scatter the patch solution σ_patch to the global solution vector σ_gl.
"""
function scatter_to_global_σ!(σ_gl, dm_RT, σ_patch, n_free_dofs_RT)
  for i = 1:n_free_dofs_RT
    σ_gl[dm_RT.patch_dofs_gl[i]] += σ_patch[i]
  end
end

"""
Build the ψ_i-weighted patch-local dof vector from the patch-local coefficient
vector.
"""
function apply_pou_weight_to_local_σ(σ_patch,
  weight_mats,
  dm_RT::DOFManager,
  patch_data::PatchData;
  check_consistency::Bool=false,
  tol=1e-10
  )
  # Initialize
  σ_scaled = zeros(size(σ_patch))
  touched = check_consistency ? falses(length(σ_patch)) : nothing

  for (n, cellid) in enumerate(patch_data.patch_cell_ids)
      update_cell_local_dofs!(dm_RT, cellid)

      # Get weighting matrix for this cell
      Wl = weight_mats[patch_data.node_to_offsets[n]]

      σ_cell = @view σ_patch[dm_RT.cell_dofs_loc]
      σ_cell_scaled = Wl * σ_cell

      @inbounds for idx_cell in eachindex(σ_cell_scaled)
          idx_patch = dm_RT.cell_dofs_loc[idx_cell]
          if check_consistency && touched[idx_patch]
              @assert isapprox(σ_scaled[idx_patch], σ_cell_scaled[idx_cell]; atol=tol) "inconsistent patch dof $idx_patch: $(σ_scaled[idx_patch]) vs $(σ_cell_scaled[idx_cell])"
          end
          σ_scaled[idx_patch] = σ_cell_scaled[idx_cell]
          check_consistency && (touched[idx_patch] = true)
      end
  end
  return σ_scaled
end

"""
    setup_patch_system!(A, RHS, linalg, dm_RT, dm_L²)

  Setup of the patch system matrix A and right-hand side vector RHS from the assembled patch objects.
"""
function setup_patch_system!(A, RHS, linalg, dm_RT, dm_L²)
  A .= 0
  RHS .= 0
  free_patch_dofs_RT = dm_RT.free_patch_dofs_loc
  free_patch_dofs_L² = dm_L².free_patch_dofs_loc
  ndofs_RT = length(free_patch_dofs_RT)
  ndofs_L² = length(free_patch_dofs_L²)
  ndofs = ndofs_RT + ndofs_L²
  RHS[1:ndofs_RT] = @view linalg.RHS_RT[free_patch_dofs_RT]
  RHS[ndofs_RT+1:ndofs] = @view linalg.RHS_L²[free_patch_dofs_L²]
  A[1:ndofs_RT, 1:ndofs_RT] = @view linalg.M[free_patch_dofs_RT, free_patch_dofs_RT]
  A[1:ndofs_RT, ndofs_RT+1:ndofs] = @view linalg.B[free_patch_dofs_RT, free_patch_dofs_L²]
  A[ndofs_RT+1:ndofs, 1:ndofs_RT] =
    transpose(@view linalg.B[free_patch_dofs_RT, free_patch_dofs_L²])
end

"""
    add_lagrange!(A, dm_RT, dm_L², Λ)

  Add the row for the Lagrange multiplier enforcing the mean-zero constraint. 
"""
function add_lagrange!(A, dm_RT, dm_L², Λ)
  ndofs_RT = count_free_dofs(dm_RT)
  ndofs_L² = count_free_dofs(dm_L²)
  ndofs = ndofs_RT + ndofs_L²
  A[ndofs+1, ndofs_RT+1:ndofs] = @view Λ[1:ndofs_L²]
  A[ndofs_RT+1:ndofs, ndofs+1] = transpose(@view Λ[1:ndofs_L²])
end

"""
    patch_hat_Ah2_contribution(patch_data, cell_Ah2_diags)

  Compute the contribution (ψ⋅Ah, ψ⋅Ah) for the given patch from the cellwise contributions.
"""
function patch_hat_Ah2_contribution(patch_data, cell_Ah2_diags)
  s = 0.0
  node_to_offsets = patch_data.node_to_offsets
  for (i, cellid) in enumerate(patch_data.patch_cell_ids)
    s += cell_Ah2_diags[cellid, node_to_offsets[i]]
  end
  s
end