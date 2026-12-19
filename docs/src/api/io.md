# Checkpoint and restart

Saving a run at a chunk boundary and resuming it, bit for bit, in a fresh
process on any thread count, rank count and backend. The functions are
TreeAMR's HDF5 extension, which loads with `using HDF5`.

```@docs
save_checkpoint
load_checkpoint
write_plain
read_plain
checkpoint_environment
```
