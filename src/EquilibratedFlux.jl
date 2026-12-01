module EquilibratedFlux
using Gridap
using Gridap.Geometry
#using BenchmarkTool

include("DOFManager.jl")
include("HatFunction.jl")
include("LinAlgAssembler.jl")
include("Patch.jl")
include("PatchAssembling.jl")
include("SpaceManager.jl")
include("Util.jl")

include("linear/AveragedFlux.jl")
include("linear/CellwiseAssembler.jl")
include("linear/FluxBuilder.jl")

include("linear-pou/CellwiseAssembler.jl")
include("linear-pou/FluxBuilder.jl")

include("nonlinear-pou/CellwiseAssembler.jl")
include("nonlinear-pou/FluxBuilder.jl")
include("nonlinear-pou/IterativePatchSolve.jl")

export build_equilibrated_flux
export build_pou_equilibrated_flux
export build_nonlinear_equilibrated_flux
export build_averaged_flux

export compute_weighted_moment_matrices

end # module
