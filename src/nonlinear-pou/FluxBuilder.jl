using LinearAlgebra
using Gridap
using Gridap.Adaptivity
using ChunkSplitters

"""
    build_equilibrated_flux(𝐀ₕ, f, model, RT_order; measure = nothing, weight= 1.0)

TODO: relevant docstring
"""
function build_nonlinear_equilibrated_flux(nonlinearity, 𝐀ₕ, f, model, RT_order; measure = nothing, weight= 1.0, return_contributions=false)
  # Setup of the patch structure
  topo = get_grid_topology(model)
  @assert all(p->p==TRI, get_polytopes(topo)) "Only simplicial meshes are currently supported."
  patches, metadata = create_patches(model, RT_order)
  
  # Assemble matrices / vectors per cell.
  spaces = build_global_spaces(model, RT_order)  
  cell_objects = build_all_nonlinear_cellwise_objects(𝐀ₕ, f, weight, spaces, model, RT_order, measure)
  
  # Allocate memory for the patch problems
  nchunks = 1#Threads.nthreads()
  linalgs = [instantiate_linalg(RT_order, 2, metadata) for _ = 1:nchunks]
  dms = build_DOFManagers(spaces)
  
  # Allocate the global coefficient vector / vector of local contributions
  σ_gl = zero(spaces.RT_space)
  η_loc = return_contributions ? zeros(length(patches)) : nothing
  
  # Solve the patchwise problems in parallel
  solve_local_nonlinear_pou_equilibration!(σ_gl.free_values, nonlinearity, patches, linalgs, cell_objects, RT_order, dms; η=η_loc)
  
  if return_contributions
    return η_loc, σ_gl # η_loc contains the local estimator contributions
  else
    return σ_gl
  end
end

function solve_local_nonlinear_pou_equilibration!(
  σ_gl, # global coefficient vector
  nonlinearity,
  patches::AbstractVector{<:Patch},
  linalgs,
  cell_objects,
  RT_order,
  (dm_RTs, dm_L²s);
  η=nothing
)  
  # Initialize multithreading
  nchunks = length(linalgs)
  BLAS_nthreads = BLAS.get_num_threads()
  BLAS.set_num_threads(1)
  
  # Allocate local coefficient vectors for each thread to avoid race conditions
  σ_gls = [zeros(size(σ_gl)) for _ = 1:nchunks]
  
  co = cell_objects
  #Threads.@threads for (patchid_range, ichunk) in chunks(1:length(patches), nchunks)
  #for (patchid_range, ichunk) in chunks(1:length(patches), nchunks)
  patchid_range = 6:6
  ichunk = 1
    for patchid in patchid_range
      # Extract the thread-local objects
      linalg = linalgs[ichunk]
      dm_L² = dm_L²s[ichunk]
      dm_RT = dm_RTs[ichunk]
      σ_gl_chunk = σ_gls[ichunk]
      patch = patches[patchid]
      
      # Change the local numbering for the current patch
      update_patch_dofs!(dm_RT, patch.data)
      update_patch_dofs!(dm_L², patch.data)
      
      ## Scatter the cell based matrices in cell_objects to the reused matrices in
      ## linalg
      matrix_scatter!(linalg.M, co.cell_mass_mats, dm_RT, dm_RT, patch.data)
      matrix_scatter!(linalg.B, co.cell_mixed_mats, dm_L², dm_RT, patch.data)
      ## Idem for vectors
      vector_scatter!(linalg.RHS_RT, co.cell_RHS_RTs, dm_RT, patch.data)
      vector_scatter!(linalg.RHS_L², co.cell_RHS_L²s, dm_L², patch.data)
      single_vector_scatter!(linalg.Λ, co.cell_Λ_vecs, dm_L², patch.data)  
      
      ## The nonlinear problem doesnt impose Neumann BCs
      #remove_homogeneous_neumann_dofs!(dm_RT, patch.data, RT_order)
      
      ## Count the free dofs for this patch once the BCs are imposed
      n_free_dofs_RT = count_free_dofs(dm_RT)
      n_free_dofs_L² = count_free_dofs(dm_L²)
      n_free_dofs = n_free_dofs_RT + n_free_dofs_L²
      
      ## Use the sub-matrices and vectors generated from the scatters to build
      ## the monolithic objects
      setup_patch_system!(linalg.A, linalg.RHS, linalg, dm_RT, dm_L²)
      ## Handle the pure Neumann case
      if patch isa InteriorPatch
        add_lagrange!(linalg.A, dm_RT, dm_L², linalg.Λ)
        n_free_dofs += 1
      end
      
      # Initialize patch quantities
      Ωpatch = Triangulation(co.model, patch.data.patch_cell_ids)
      dxp = Measure(Ωpatch, 2 * RT_order + 2)
      Qₕpatch = CellData.get_cell_quadrature(dxp)
      reassemble_A11_patch! = (linalg, a_i) -> reassemble_A11!(
        linalg, a_i, co.model, co.duRT, co.dvRT, Qₕpatch, dm_RT, patch.data)
      
      # Solve the local saddle-point problem
      println("Solving patch $patchid with $(n_free_dofs) free dofs.")
      solve_patch_nonlinear!(nonlinearity, linalg, n_free_dofs, reassemble_A11_patch!)
      
      ## Scatter to the global FE object's free_values
      #σ_patch = apply_pou_weight_to_local_σ(linalg.σ_loc, co.reffe_W_mats, dm_RT, patch.data;
      #  check_consistency=true)
      σ_patch = linalg.σ_loc
      scatter_to_global_σ!(σ_gl_chunk, dm_RT, σ_patch, n_free_dofs_RT)

      if !isnothing(η)
        @error "Not implemented yet."
      end
    end
  #end
  σ_gl .+= sum(σ_gls)
  BLAS.set_num_threads(BLAS_nthreads)
  η, σ_gl
end