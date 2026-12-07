if(NOT TARGET strata_grammar)
    add_library(strata_grammar STATIC
        src/program/grammar/grammar.cpp
        src/program/grammar/guard.cpp
        src/program/grammar/json_schema.cpp
        src/program/grammar/schema.cpp
        src/program/grammar/schema_convert.cpp
    )
    target_include_directories(strata_grammar PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(strata_grammar PUBLIC cxx_std_17)
    if(TARGET strata_warnings)
        target_link_libraries(strata_grammar PRIVATE strata_warnings)
    endif()
    if(TARGET strata_artifact)
        target_link_libraries(strata_grammar PUBLIC strata_artifact)
    endif()
endif()

if(STRATA_BUILD_TESTS AND NOT TARGET grammar_guard_test)
    add_executable(grammar_guard_test tests/core/grammar_guard_test.cpp)
    target_link_libraries(grammar_guard_test PRIVATE strata_grammar)
    add_test(NAME grammar_guard_test COMMAND grammar_guard_test)
endif()
