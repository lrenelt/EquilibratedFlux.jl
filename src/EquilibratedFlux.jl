module EquilibratedFlux
using Gridap
using Gridap.Geometry
#using BenchmarkTools

include("DOFManager.jl")
include("HatFunction.jl")
include("LinAlgAssembler.jl")
include("Patch.jl")
include("PatchAssembling.jl")
include("SpaceManager.jl")
include("Util.jl")

include("AveragedFlux.jl")
include("CellwiseAssembler.jl")
include("FluxBuilder.jl")

export build_equilibrated_flux
export build_averaged_flux

end # module
