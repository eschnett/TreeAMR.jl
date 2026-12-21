# A checkpoint over a distributed forest stops at the first verb its
# communicator lacks, by name, rather than write this rank's blocks as if
# they were the whole mesh. A rank is simulated in process, as in
# `partition_tests.jl`, by the communicator of `helpers/partition.jl`
# (`PartitionCommunicator`, `rank_forest`), which answers its rank, the
# rank count and the forest digest, and nothing else.

@testset "A checkpoint over a distributed forest refuses a communicator by verb" begin
    # The failure: a save that writes one rank's blocks as the whole
    # checkpoint, or fails inside HDF5, when its communicator cannot
    # agree on the arguments.
    serial = nested_forest(Val(2); N=8)
    forest = rank_forest(serial, 1, 3)
    fs = FieldSet(forest, 1; G=2)
    @test_throws "does not implement `allgather`" save_checkpoint(
        tempname(), forest; fieldsets=("u" => fs,), application="A" => 1)
end
