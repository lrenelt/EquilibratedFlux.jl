using Gridap
using Gridap.CellData
using Gridap.Fields
using Gridap.ReferenceFEs

function _get_hat_function_cellfield(i, basis_data,
  model::DiscreteModel;
  Ω::Triangulation = Triangulation(model)
  )  
  cell_to_ith_node(c) = c[i]
  A = lazy_map(cell_to_ith_node, basis_data)
  GenericCellField(A, Ω, ReferenceDomain())
end

function _get_hat_functions_on_cells(model)
  # Always order 1
  reffe = ReferenceFE(lagrangian, Float64, 1)
  V0 = TestFESpace(model, reffe; conformity = :H1, dirichlet_tags = "boundary")
  fe_basis = get_fe_basis(V0)
  bd = Gridap.CellData.get_data(fe_basis)
  #@show typeof(bd)
  bd
end