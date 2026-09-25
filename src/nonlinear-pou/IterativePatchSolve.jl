"""
  Reassemble the A11 block for a given linearization point.
"""
function reassemble_A11!(linalg, a_i,
    model::DiscreteModel,
    duRT, dvRT,
    Qₕ::CellQuadrature,
    dm_RT::DOFManager,
    patch_data
    )
    # Obtain the cellwise A11 matrices for all cells in the patch
    cell_A11_mats = _build_patch_linearized_A11_block(
        a_i, model, duRT, dvRT, Qₕ, patch_data)

    # Redistribute to the correct location in the full matrix
    fill!(linalg.M, 0)
    for (patch_cell, cellid) in enumerate(patch_data.patch_cell_ids)
        update_cell_local_dofs!(dm_RT, cellid)
        cell_mat = cell_A11_mats[patch_cell, patch_data.node_to_offsets[patch_cell]]
        for i in axes(cell_mat, 1)
            for j in axes(cell_mat, 2)
                linalg.M[dm_RT.cell_dofs_loc[i], dm_RT.cell_dofs_loc[j]] += cell_mat[i, j]
            end
        end
    end
    nothing
end

function _build_patch_linearized_A11_block(a_i, model, duRT, dvRT, Qₕ, patch_data)
  hat_fns_on_cells = _get_hat_functions_on_cells(model)
  A11_form(ψ) = ∫(ψ * a_i * duRT ⋅ dvRT) * Qₕ
  cell_A11_mats = Matrix{Any}(undef, length(patch_data.patch_cell_ids), nodes_per_cell)
  for i = 1:nodes_per_cell
    ψᵢ = _get_hat_function_cellfield(i, hat_fns_on_cells, model;
      Ω=Triangulation(model, patch_data.patch_cell_ids))
    cell_A11 = parallel_smart_collect(A11_form(ψᵢ))
    for (patch_cell, cellid) in enumerate(patch_data.patch_cell_ids)
      cell_A11_mats[patch_cell, i] = cell_A11[cellid]
    end
  end
  cell_A11_mats
end

"""
    solve_patch_nonlinear!(linalg, n_free_dofs; update_linearization!=nothing,
                           atol=1e-10, rtol=1e-8, maxiter=50)

  Solve one patch problem by iterative linearization. 
  The function 'update_linearization!' should take 'linalg' and the current approximation of 'a(σ)'
  and update 'linalg' in place.
"""
function solve_patch_nonlinear!(nonlinearity, linalg,
    n_free_dofs::Int,
    update_linearization!::Function;
    atol::Float64 = 1e-10,
    rtol::Float64 = 1e-8,
    maxiter::Int = 50
    ) 
    # Initialize σ_{i-1} and σ_i
    σ_previous = zeros(eltype(linalg.σ_loc), n_free_dofs)
    σ_current = @view linalg.σ_loc[1:n_free_dofs]

    # Iterative linearization loop
    for iteration = 1:maxiter
        if iteration > 1 && !isnothing(update_linearization!)
            nothing
            #update_linearization!(linalg, nonlinearity.(norm.(σ_previous)))
        end

        solve_patch!(linalg, n_free_dofs)
        #println("Iteration $iteration: \n  σ_current = $σ_current, \n  σ_previous = $σ_previous \n")

        return linalg

        #=
        difference = norm(σ_current - σ_previous)
        scale = max(norm(σ_current), norm(σ_previous), one(difference))
        if difference <= atol + rtol * scale
            return linalg
        end
        σ_previous .= linalg.σ_loc[1:n_free_dofs]
        =#
    end

    error("Nonlinear patch solve did not converge in $maxiter iterations")
end