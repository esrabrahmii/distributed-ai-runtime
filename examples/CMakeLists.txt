add_executable(01_mlp_forward 01_mlp_forward.cc)
target_link_libraries(01_mlp_forward PRIVATE airt)

add_executable(02_mlp_graph 02_mlp_graph.cc)
target_link_libraries(02_mlp_graph PRIVATE airt)

add_executable(03_parallel_branches 03_parallel_branches.cc)
target_link_libraries(03_parallel_branches PRIVATE airt)

add_executable(04_checkpoint 04_checkpoint.cc)
target_link_libraries(04_checkpoint PRIVATE airt)

add_executable(05_distributed 05_distributed.cc)
target_link_libraries(05_distributed PRIVATE airt)
add_dependencies(05_distributed airt_worker)

if(AIRT_HAVE_LLVM)
    add_executable(06_jit_hello 06_jit_hello.cc)
    target_link_libraries(06_jit_hello PRIVATE airt)

    add_executable(07_jit_fusion 07_jit_fusion.cc)
    target_link_libraries(07_jit_fusion PRIVATE airt)
endif()
