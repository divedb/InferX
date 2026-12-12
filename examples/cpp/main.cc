#include <iostream>

#include "generate.h"

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "Usage: inferx_engine_example MODEL_DIR PROMPT\n";
    return 2;
  }

  inferx::ModelConfig model;
  model.model_dir = argv[1];
  inferx::CacheConfig cache;
  cache.kv_cache_memory_bytes = 256 * 1024 * 1024;
  inferx::SchedulerConfig scheduler;
  scheduler.max_num_seqs = 2;
  scheduler.max_num_batched_tokens = 512;
  auto service = inferx::TokenizerService::Create(model, 1, 8);
  if (!service.ok()) {
    std::cerr << service.status() << '\n';
    return 1;
  }
  auto engine = inferx::Engine::Create(model, cache, scheduler, {}, {}, *service);
  if (!engine.ok()) {
    std::cerr << engine.status() << '\n';
    return 1;
  }

  auto status = inferx::example::Run(**engine, argv[2], std::cout);
  (*engine)->RequestStop();
  (*engine)->WaitStopped();
  if (!status.ok()) {
    std::cerr << status << '\n';
    return 1;
  }
  std::cout << '\n';
  return 0;
}
