using Gridap
using Gridap.ReferenceFEs
using LinearAlgebra: I

using EquilibratedFlux: _build_pou_weighted_moment_matrices

let
    for k=1:3
        reffeRT = ReferenceFE(TRI, raviart_thomas, Float64, k)
        W = _build_pou_weighted_moment_matrices(reffeRT)
        @assert sum(W) ≈ Matrix(I, size(W[1])...)
    end
end