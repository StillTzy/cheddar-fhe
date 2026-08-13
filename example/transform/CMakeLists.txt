set(TRANSFORMER_COMMON_SOURCES
  common/config.cpp
  common/bootstrap.cpp
  common/environment.cpp
  common/numerical.cpp
  common/packing.cpp
  common/transform.cpp
  pcmm/pcmm.cpp
  rope/rope.cpp
  ccmm/ccmm.cpp
  norm/rmsnorm.cpp
  softmax/softmax.cpp
  ffn/silu.cpp
  residual/residual.cpp
)

add_library(transformer_common STATIC ${TRANSFORMER_COMMON_SOURCES})
target_include_directories(transformer_common PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(transformer_common PUBLIC
  cheddar
  nlohmann_json::nlohmann_json
)
target_compile_options(transformer_common PRIVATE -Wall -O3)
target_compile_definitions(transformer_common PUBLIC
  CHEDDAR_TRANSFORM_WORD_BITS=${TRANSFORM_WORD_BITS}
)

add_executable(test_transformer_layout
  test/test_transformer_layout.cpp
)
target_link_libraries(test_transformer_layout PRIVATE transformer_common)
target_compile_options(test_transformer_layout PRIVATE -Wall -O3)
target_compile_definitions(test_transformer_layout PRIVATE
  TRANSFORMER_PARAMETER_DIR="${CMAKE_SOURCE_DIR}/parameters"
)

foreach(test_name pcmm rope ccmm)
  add_executable(test_${test_name} test/test_${test_name}.cpp)
  target_link_libraries(test_${test_name} PRIVATE transformer_common)
  target_compile_options(test_${test_name} PRIVATE -Wall -O3)
  target_compile_definitions(test_${test_name} PRIVATE
    TRANSFORMER_PARAMETER_DIR="${CMAKE_SOURCE_DIR}/parameters"
  )
endforeach()

foreach(test_name rmsnorm softmax silu gated_multiply)
  add_executable(test_${test_name} test/test_${test_name}.cpp)
  target_link_libraries(test_${test_name} PRIVATE transformer_common)
  target_compile_options(test_${test_name} PRIVATE -Wall -O3)
  target_compile_definitions(test_${test_name} PRIVATE
    TRANSFORMER_PARAMETER_DIR="${CMAKE_SOURCE_DIR}/parameters"
  )
endforeach()

foreach(test_name attention_pipeline ffn_pipeline)
  add_executable(test_${test_name} test/test_${test_name}.cpp)
  target_link_libraries(test_${test_name} PRIVATE transformer_common)
  target_compile_options(test_${test_name} PRIVATE -Wall -O3)
  target_compile_definitions(test_${test_name} PRIVATE
    TRANSFORMER_PARAMETER_DIR="${CMAKE_SOURCE_DIR}/parameters"
  )
endforeach()

add_executable(test_online_primitives
  test/test_online_primitives.cpp
)
target_link_libraries(test_online_primitives PRIVATE transformer_common)
target_compile_options(test_online_primitives PRIVATE -Wall -O3)
target_compile_definitions(test_online_primitives PRIVATE
  TRANSFORMER_PARAMETER_DIR="${CMAKE_SOURCE_DIR}/parameters"
)
