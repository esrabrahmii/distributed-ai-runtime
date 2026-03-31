add_executable(bench_matmul bench_matmul.cc)
target_link_libraries(bench_matmul PRIVATE airt benchmark::benchmark_main)

add_executable(bench_executor bench_executor.cc)
target_link_libraries(bench_executor PRIVATE airt benchmark::benchmark_main)
