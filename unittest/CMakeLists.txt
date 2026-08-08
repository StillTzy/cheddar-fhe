include(FetchContent)

FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG release-1.12.1
)
FetchContent_MakeAvailable(googletest)

add_compile_definitions(
  PARAM_DIR="${CMAKE_CURRENT_BINARY_DIR}"
)

add_executable(basic_test BasicTest.cpp)
target_link_libraries(basic_test
                      PRIVATE cheddar gtest_main nlohmann_json::nlohmann_json)

add_executable(dispatch_layout_test DispatchLayout.cpp
               ${CMAKE_SOURCE_DIR}/example/moe/dispatch/dispatch.cpp
               ${CMAKE_SOURCE_DIR}/example/moe/common/layout.cpp
               ${CMAKE_SOURCE_DIR}/example/moe/common/utils.cpp)
target_include_directories(dispatch_layout_test PRIVATE
                           ${CMAKE_SOURCE_DIR}/example/moe)
target_link_libraries(dispatch_layout_test
                      PRIVATE cheddar gtest_main nlohmann_json::nlohmann_json)

add_executable(moe_layout_test MoeLayout.cpp
               ${CMAKE_SOURCE_DIR}/example/moe/common/layout.cpp)
target_include_directories(moe_layout_test PRIVATE
                           ${CMAKE_SOURCE_DIR}/example/moe)
target_link_libraries(moe_layout_test PRIVATE gtest_main)

set(TRANSFORMER_COMMON_SOURCES
    ${CMAKE_SOURCE_DIR}/example/transform/common/config.cpp
    ${CMAKE_SOURCE_DIR}/example/transform/common/packing.cpp)

add_executable(transformer_layout_test TransformerLayout.cpp
               ${TRANSFORMER_COMMON_SOURCES})
target_include_directories(transformer_layout_test PRIVATE
                           ${CMAKE_SOURCE_DIR}/example/transform)
target_link_libraries(transformer_layout_test PRIVATE gtest_main)

add_executable(transformer_packing_test TransformerPacking.cpp
               ${TRANSFORMER_COMMON_SOURCES})
target_include_directories(transformer_packing_test PRIVATE
                           ${CMAKE_SOURCE_DIR}/example/transform)
target_link_libraries(transformer_packing_test PRIVATE gtest_main)

if (ENABLE_EXTENSION)
  add_executable(boot_test Bootstrapping.cpp)
  target_link_libraries(boot_test
                        PRIVATE cheddar gtest_main nlohmann_json::nlohmann_json)
endif()

configure_file(${CMAKE_SOURCE_DIR}/parameters/bootparam_30.json
               ${CMAKE_CURRENT_BINARY_DIR}/bootparam_30.json COPYONLY)
configure_file(${CMAKE_SOURCE_DIR}/parameters/bootparam_35.json
               ${CMAKE_CURRENT_BINARY_DIR}/bootparam_35.json COPYONLY)
configure_file(${CMAKE_SOURCE_DIR}/parameters/bootparam_40.json
               ${CMAKE_CURRENT_BINARY_DIR}/bootparam_40.json COPYONLY)
configure_file(${CMAKE_SOURCE_DIR}/parameters/bootparam_40_64bit.json
               ${CMAKE_CURRENT_BINARY_DIR}/bootparam_40_64bit.json COPYONLY)
