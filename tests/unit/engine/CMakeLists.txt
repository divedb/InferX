# rank_executor_test includes the private src/engine header;
# model_runner_graph_gpu_test shares the models test fixture header.
include_directories(${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tests/unit/models)

foreach(test_name IN ITEMS engine engine_core engine_generation engine_embedding)
  inferx_add_test(
    NAME ${test_name}_test
    SRCS ${test_name}_test.cc
    DEPS inferx::engine inferx_test_core
    LABELS unit
  )
endforeach()

inferx_add_test(
  NAME session_types_test
  SRCS session_types_test.cc
  DEPS inferx::engine
  LABELS unit
)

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

# Decode-graph parity: captured uniform-decode replay vs eager logits
# over the synthetic Qwen3 checkpoint (docs/design_review.md §5.7).
inferx_add_test(
  NAME model_runner_graph_gpu_test
  SRCS model_runner_graph_gpu_test.cc
  DEPS inferx::engine
  LABELS unit
  GPU
)

inferx_add_test(
  NAME engine_example_test
  SRCS engine_example_test.cc
  DEPS inferx_example_generation inferx_test_core
  LABELS unit
)
