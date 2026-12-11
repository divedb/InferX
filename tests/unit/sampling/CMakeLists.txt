inferx_add_test(
  NAME sampling_test
  SRCS sampling_test.cc
  DEPS inferx::sampling
  LABELS unit
  GPU
)

