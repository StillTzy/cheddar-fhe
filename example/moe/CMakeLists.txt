add_executable(routing_matrix
  composite_sign.cpp
  routing.cpp
  routing_matrix.cpp
  utils.cpp
)

add_executable(dispatch_matrix
  composite_sign.cpp
  dispatch.cpp
  dispatch_naive.cpp
  dispatch_ccmm.cpp
  dispatch_matrix.cpp
  routing.cpp
  utils.cpp
)

target_link_libraries(routing_matrix
  PRIVATE
    cheddar
    nlohmann_json::nlohmann_json
)

target_compile_options(routing_matrix PRIVATE -Wall -O3)
target_compile_definitions(routing_matrix PRIVATE
  MOE_PARAMETER_DIR="${CMAKE_SOURCE_DIR}/parameters"
)

target_link_libraries(dispatch_matrix
  PRIVATE
    cheddar
    nlohmann_json::nlohmann_json
)
target_compile_options(dispatch_matrix PRIVATE -Wall -O3)
target_compile_definitions(dispatch_matrix PRIVATE
  MOE_PARAMETER_DIR="${CMAKE_SOURCE_DIR}/parameters"
)
