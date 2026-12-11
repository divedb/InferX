# rank_executor_test includes the private src/engine header.
include_directories(${PROJECT_SOURCE_DIR}/src)

inferx_add_test(
  NAME request_test
  SRCS request_test.cc
  DEPS inferx::engine
  LABELS unit
)

inferx_add_test(
  NAME command_queue_test
  SRCS command_queue_test.cc
  DEPS inferx::engine
  LABELS unit
)

inferx_add_test(
  NAME output_processor_test
  SRCS output_processor_test.cc
  DEPS inferx::engine
  LABELS unit
)

inferx_add_test(
  NAME engine_loop_test
  SRCS engine_loop_test.cc
  DEPS inferx::engine
  LABELS unit
)

inferx_add_test(
  NAME rank_executor_test
  SRCS rank_executor_test.cc
  DEPS inferx::engine
  LABELS unit
)

inferx_add_test(
  NAME scheduler_output_test
  SRCS scheduler_output_test.cc
  DEPS inferx::engine
  LABELS unit
)

inferx_add_test(
  NAME scheduler_test
  SRCS scheduler_test.cc
  DEPS inferx::engine
  LABELS unit
)
inferx_add_test(
  NAME scheduler_prefix_test
  SRCS scheduler_prefix_test.cc
  DEPS inferx::engine
  LABELS unit
)
inferx_add_test(
  NAME scheduler_preempt_test
  SRCS scheduler_preempt_test.cc
  DEPS inferx::engine
  LABELS unit
)

inferx_add_test(
  NAME input_batch_test
  SRCS input_batch_test.cc
  DEPS inferx::engine
  LABELS unit
)

inferx_add_test(
  NAME worker_test
  SRCS worker_test.cc
  DEPS inferx::engine
  LABELS unit
)
