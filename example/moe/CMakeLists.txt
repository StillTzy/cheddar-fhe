set(MOE_COMMON_SOURCES
  common/layout.cpp
  common/utils.cpp
)

set(MOE_ROUTING_SOURCES
  routing/composite_sign.cpp
  routing/routing.cpp
  routing/softmax.cpp
  routing/routing_frontend.cpp
)

set(MOE_EXPERT_SOURCES
  expert/expert.cpp
  expert/gelu.cpp
  expert/swiglu.cpp
)

add_executable(test_routing
  ${MOE_COMMON_SOURCES}
  ${MOE_ROUTING_SOURCES}
  test/test_routing.cpp
)

add_executable(test_routing_bitonic
  ${MOE_COMMON_SOURCES}
  routing/composite_sign.cpp
  routing/routing_bitonic.cpp
  test/test_routing_bitonic.cpp
)

add_executable(test_routing_ranking_independent
  ${MOE_COMMON_SOURCES}
  routing/composite_sign.cpp
  routing/routing_naiveblocked.cpp
  test/test_routing_ranking_independent.cpp
)

add_executable(test_softmax
  ${MOE_COMMON_SOURCES}
  ${MOE_ROUTING_SOURCES}
  test/test_softmax.cpp
)

add_executable(test_expert
  ${MOE_COMMON_SOURCES}
  ${MOE_EXPERT_SOURCES}
  test/test_expert.cpp
)

add_executable(test_expert_pipeline
  ${MOE_COMMON_SOURCES}
  ${MOE_EXPERT_SOURCES}
  dispatch/dispatch.cpp
  combine/combine.cpp
  test/test_expert_pipeline.cpp
)

add_executable(test_dispatch
  ${MOE_COMMON_SOURCES}
  ${MOE_ROUTING_SOURCES}
  dispatch/dispatch.cpp
  dispatch/dispatch_naive.cpp
  dispatch/dispatch_ccmm.cpp
  test/test_dispatch.cpp
)

add_executable(test_combine
  ${MOE_COMMON_SOURCES}
  ${MOE_ROUTING_SOURCES}
  combine/combine.cpp
  combine/combine_naive.cpp
  combine/combine_ccmm.cpp
  combine/combine_dense.cpp
  test/test_combine.cpp
)

foreach(target
    test_routing
    test_routing_bitonic
    test_routing_ranking_independent
    test_softmax
    test_expert
    test_expert_pipeline
    test_dispatch
    test_combine)
  target_include_directories(${target} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_link_libraries(${target}
    PRIVATE
      cheddar
      nlohmann_json::nlohmann_json
  )
  target_compile_options(${target} PRIVATE -Wall -O3)
  target_compile_definitions(${target} PRIVATE
    MOE_PARAMETER_DIR="${CMAKE_SOURCE_DIR}/parameters"
    CHEDDAR_MOE_WORD_BITS=${MOE_WORD_BITS}
  )
endforeach()
