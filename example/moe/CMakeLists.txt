set(MOE_COMMON_SOURCES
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

add_executable(routing_matrix
  ${MOE_COMMON_SOURCES}
  ${MOE_ROUTING_SOURCES}
  routing/routing_matrix.cpp
)

add_executable(softmax_matrix
  ${MOE_COMMON_SOURCES}
  ${MOE_ROUTING_SOURCES}
  routing/softmax_matrix.cpp
)

add_executable(expert_matrix
  ${MOE_COMMON_SOURCES}
  ${MOE_EXPERT_SOURCES}
  expert/expert_matrix.cpp
)

add_executable(expert_pipeline_matrix
  ${MOE_COMMON_SOURCES}
  ${MOE_EXPERT_SOURCES}
  dispatch/dispatch.cpp
  combine/combine.cpp
  expert/expert_pipeline_matrix.cpp
)

add_executable(dispatch_matrix
  ${MOE_COMMON_SOURCES}
  ${MOE_ROUTING_SOURCES}
  dispatch/dispatch.cpp
  dispatch/dispatch_naive.cpp
  dispatch/dispatch_ccmm.cpp
  dispatch/dispatch_matrix.cpp
)

add_executable(combine_matrix
  ${MOE_COMMON_SOURCES}
  ${MOE_ROUTING_SOURCES}
  combine/combine.cpp
  combine/combine_naive.cpp
  combine/combine_ccmm.cpp
  combine/combine_dense.cpp
  combine/combine_matrix.cpp
)

foreach(target routing_matrix softmax_matrix expert_matrix expert_pipeline_matrix dispatch_matrix combine_matrix)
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
  )
endforeach()
