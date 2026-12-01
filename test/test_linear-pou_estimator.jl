using EquilibratedFlux
using Gridap
using Gridap.Adaptivity
using LinearAlgebra: norm

# The first argument selects the CSV output path.
output_path = isempty(ARGS) ? "estimator_refinement.csv" : only(ARGS)

let
  orders = 1:4
  max_dofs = 1e4
  f(x) = 1.0
  g(x) = 0.0
  norm2(v, dx) = sum(∫(v ⋅ v) * dx)
  function refine_global(model)
    refine(model; refinement_method="nvb")
  end

  open(output_path, "w") do csv
    println(csv, join((
      "degree", "rt_order", "refinement_level", "dofs", "cells", "h", "reference_cells",
      "h1_error", "linear_estimator", "linear_efficiency",
      "linear_patch_estimator", "pou_estimator", "pou_efficiency",
      "pou_patch_estimator", "linear_equilibrium_moment",
      "pou_equilibrium_moment",
    ), ','))

    for order in orders
      refinement_level = 0
      reffe = ReferenceFE(lagrangian, Float64, order)
      while true
        ncells_x = 2^(refinement_level + 1)
        model = simplexify(CartesianDiscreteModel((0, 1, 0, 1), (ncells_x, ncells_x)))
        Ω = Triangulation(model)
        # Use the same quadrature in the primal and both patch problems.
        dx = Measure(Ω, 2 * order + 6)
        V = TestFESpace(model, reffe;
                        conformity=:H1, dirichlet_tags="boundary")
        dofs = num_free_dofs(V)
        dofs > max_dofs && break
        U = TrialFESpace(V, g)
        uh = solve(AffineFEOperator(
          (u, v) -> ∫(∇(v) ⋅ ∇(u)) * dx,
          v -> ∫(v * f) * dx, U, V))

        reference_model = refine_global(model)
        Ω_ref = Triangulation(reference_model)
        dx_ref = Measure(Ω_ref, 2 * order + 6)
        V_ref = TestFESpace(reference_model, reffe;
                            conformity=:H1, dirichlet_tags="boundary")
        U_ref = TrialFESpace(V_ref, g)
        u_ref = solve(AffineFEOperator(
          (u, v) -> ∫(∇(v) ⋅ ∇(u)) * dx_ref,
          v -> ∫(v * f) * dx_ref, U_ref, V_ref))
        h1_error = sqrt(norm2(∇(u_ref) - ∇(uh), dx_ref))

        η_linear, σ_linear = build_equilibrated_flux(
          -∇(uh), f, model, order; measure=dx, return_contributions=true)
        η_pou, σ_pou = build_pou_equilibrated_flux(
          -∇(uh), f, model, order; measure=dx, return_contributions=true)
        linear_estimator = sqrt(norm2(σ_linear + ∇(uh), dx))
        pou_estimator = sqrt(norm2(σ_pou + ∇(uh), dx))
        # Both APIs return half-squared local residual norms.
        linear_patch_estimator = sqrt(3 * 2 * sum(η_linear))
        pou_patch_estimator = sqrt(2 * sum(η_pou))

        Q = FESpace(model, ReferenceFE(lagrangian, Float64, order); conformity=:L2)
        q = get_fe_basis(Q)
        function equilibrium_moment(σ)
          contributions = Gridap.CellData.get_contribution(
            ∫((∇ ⋅ σ - f) * q) * dx, Ω)
          maximum(maximum(abs, m) for m in contributions)
        end
        linear_moment = equilibrium_moment(σ_linear)
        pou_moment = equilibrium_moment(σ_pou)

        cell_coords = Gridap.Geometry.get_cell_coordinates(Ω)
        h = maximum(maximum(norm(a - b) for a in cell for b in cell) for cell in cell_coords)
        values = (order, order, refinement_level, dofs, num_cells(Ω), h, num_cells(Ω_ref), h1_error,
                  linear_estimator, linear_estimator / h1_error,
                  linear_patch_estimator, pou_estimator, pou_estimator / h1_error,
                  pou_patch_estimator, linear_moment, pou_moment)
        println(csv, join(values, ','))
        flush(csv)
        println("degree $order, refinement $refinement_level, $dofs dofs: reference error = $h1_error")
        refinement_level += 1
      end
    end
  end
end
println("Refinement results written to $output_path")
