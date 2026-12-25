cmake_minimum_required(VERSION 3.18)
project(h3-ncnn-vulkan LANGUAGES C CXX)

include(GNUInstallDirs)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}")

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the build type" FORCE)
endif()

get_filename_component(H3_PROJECT_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

add_executable(h3-ncnn-vulkan
    main.cpp
    models.cpp
    snake.cpp
    h3ffn.cpp
    lora.cpp
    safetensors.cpp
    memory_budget.cpp
    runtime.cpp
    vk_runtime.cpp
    allocation_layout.cpp
    shape_memory.cpp
    condition_tables.cpp
    modulation_builder.cpp
    reference_kv.cpp
    transformer_graph.cpp
    tokenizer.cpp
    text_encoder.cpp
    vision.cpp
    image_io.cpp
    video_io.cpp
    live_webm.cpp
    webm_video.cpp
    matroska_input.cpp
    audio_io.cpp
    scheduler.cpp
    attention_layout.cpp
    attention_tiles.cpp
    headgroup_attention.cpp
    h3_adaln.cpp
    h3_quant_ffn.cpp
    transformer_tiles.cpp
    transformer.cpp
    quant_gemm.cpp
    codec_pruner.cpp
    spectral.cpp
    ref_lora.cpp
    taeh3.cpp
    latent_motion.cpp
    latent_upscaler.cpp
    relay_vsr.cpp
    dwd_decoder.cpp
    vae.cpp
    vae_encoder.cpp
    vae_tiles.cpp
    audio_vae.cpp
    reference_input.cpp
    pipeline.cpp)
# Embed the GLSL sources so installed binaries can compile for the selected device.
foreach(shader h3ffn h3ffn_sg h3ffn_cm h3ffn_cm_packed_a h3ffn_bf16s_cm h3ffn_convert_fp16 h3ffn_pack_bf16
        h3attention h3attention_sg h3attention_cm h3attention_bf16s_cm
        h3attention_layout h3attention_convert_fp16
        h3attention_sage_kmean h3attention_sage_quant h3attention_sage_v_fp16 h3attention_sage_i8_pack1)
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/shader/${shader}.comp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
    file(READ "${source}" ${shader})
endforeach()

# Fix the shader interfaces at build time and share the GLSL body between them.
function(h3_shader_variant name shader)
    set(defines "")
    foreach(define IN LISTS ARGN)
        string(APPEND defines "#define ${define} 1\n")
    endforeach()
    string(REPLACE "#version 450\n" "#version 450\n${defines}" source "${${shader}}")
    set(${name} "${source}" PARENT_SCOPE)
endfunction()

foreach(shader h3ffn h3ffn_sg h3ffn_cm)
    h3_shader_variant(${shader}_gate ${shader} H3FFN_GATE)
    h3_shader_variant(${shader}_lora ${shader} H3FFN_LORA)
    h3_shader_variant(${shader}_gate_lora ${shader} H3FFN_GATE H3FFN_LORA)
endforeach()
h3_shader_variant(h3ffn_cm_packed_a_gate h3ffn_cm_packed_a H3FFN_GATE)
h3_shader_variant(h3ffn_bf16s_cm_single h3ffn_bf16s_cm H3FFN_SINGLE_SUBGROUP)

foreach(shader h3attention h3attention_sg h3attention_cm h3attention_bf16s_cm)
    h3_shader_variant(${shader}_segmented ${shader} H3_SEGMENTED)
endforeach()
foreach(shader h3attention_cm h3attention_bf16s_cm)
    h3_shader_variant(${shader}_convert_p ${shader} H3_ATTENTION_CONVERT_P)
    h3_shader_variant(${shader}_convert_p_segmented ${shader} H3_ATTENTION_CONVERT_P H3_SEGMENTED)
endforeach()
foreach(shader h3attention h3attention_sg)
    h3_shader_variant(${shader}_fallback ${shader} H3_ATTENTION_RANGE_FALLBACK)
    h3_shader_variant(${shader}_fallback_segmented ${shader} H3_ATTENTION_RANGE_FALLBACK H3_SEGMENTED)
endforeach()

configure_file(shader/h3ffn_shaders.h.in h3ffn_shaders.h @ONLY)
configure_file(shader/h3attention_layout_shader.h.in h3attention_layout_shader.h @ONLY)
configure_file(shader/h3attention_shaders.h.in h3attention_shaders.h @ONLY)
target_include_directories(h3-ncnn-vulkan PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(h3-ncnn-vulkan PRIVATE cxx_std_17)
option(NCNN_DISABLE_RTTI "Build without C++ RTTI" ON)
option(NCNN_DISABLE_EXCEPTION "Build without C++ exceptions" ON)
set(h3_cxx_options "")
if(MSVC)
    if(NCNN_DISABLE_RTTI)
        list(APPEND h3_cxx_options /GR-)
    endif()
    if(NCNN_DISABLE_EXCEPTION)
        list(APPEND h3_cxx_options /EHs-c- /D_HAS_EXCEPTIONS=0)
    endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    if(NCNN_DISABLE_RTTI)
        list(APPEND h3_cxx_options -fno-rtti)
    endif()
    if(NCNN_DISABLE_EXCEPTION)
        list(APPEND h3_cxx_options -fno-exceptions)
    endif()
endif()
target_compile_options(h3-ncnn-vulkan PRIVATE ${h3_cxx_options})

include(deps_ncnn.cmake)
include(deps_codec.cmake)
find_package(Threads REQUIRED)
target_link_libraries(h3-ncnn-vulkan PRIVATE ncnn ${DEPS_CODEC_LIBRARIES} Threads::Threads)

if(WIN32)
    target_link_libraries(h3-ncnn-vulkan PRIVATE psapi shell32)
endif()

install(TARGETS h3-ncnn-vulkan RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES "${H3_PROJECT_DIR}/README.md" "${H3_PROJECT_DIR}/LICENSE"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/h3-ncnn-vulkan)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/ncnn/LICENSE.txt"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/h3-ncnn-vulkan RENAME ncnn-LICENSE.txt OPTIONAL)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/ncnn/glslang/LICENSE.txt"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/h3-ncnn-vulkan RENAME glslang-LICENSE.txt OPTIONAL)
