include(GoogleTest)

add_executable(airt_tests
    test_shape.cc
    test_tensor.cc
    test_ops.cc
    test_graph.cc
    test_executor.cc
    test_thread_pool.cc
    test_parallel_executor.cc
    test_io.cc
    test_kv_store.cc
    test_rpc.cc
    test_jit.cc
    test_jit_fusion.cc
)
target_link_libraries(airt_tests PRIVATE airt GTest::gtest_main)
gtest_discover_tests(airt_tests)
