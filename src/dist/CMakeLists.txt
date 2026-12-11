# Collectives sit behind dist/comm.h: SingleRankComm (identity), LoopbackComm
# (in-process virtual ranks, the sharded-execution reference), and NcclComm
# (dlopen'd libnccl for multi-process worlds).
inferx_add_library(
  NAME comm
  SRCS
    loopback_comm.cc
    nccl_comm.cc
  DEPS inferx::ops
  PRIVATE_DEPS ${CMAKE_DL_LIBS}
)

# inferx_topology -- the resolved rank mesh (docs/executor.md §5): the
# immutable, deterministic rank/coordinate/device map and communicator
# groups every rank agrees on.
inferx_add_library(
  NAME topology
  SRCS
    topology.cc
  DEPS
    inferx::core
    inferx::config
)

# inferx_shard -- declarative weight partitioning (docs/executor.md §7.1):
# ShardSpec -> LocalShape single source of truth, ParallelContext view,
# pipeline ownership.
inferx_add_library(
  NAME shard
  SRCS
    shard.cc
  DEPS
    inferx::topology
)

# NOTE: the multi-process IPC worker path (worker_ipc/worker_launch/
# worker_main, target inferx::dist) was deleted 2026-12-11 -- it had no
# live callers, its world>1 mode never worked (one command queue shared
# across ranks), and its engine loop was superseded by EngineLoop
# (docs/design_review.md 5.3). dist/ keeps only the TP data plane:
# collectives (comm), topology, shard.
