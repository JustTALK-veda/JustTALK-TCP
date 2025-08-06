cmake_minimum_required(VERSION 3.16)      # 라즈파이 apt 기준 3.28-backport까지 있음
project(JustTalk LANGUAGES CXX)

# ───── 공통 컴파일 옵션 ─────
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)     # clangd 등 LSP용

# 사용자 옵션 정의 (OFF가 기본)
option(DEBUG "Enable -g for debugging" OFF)
option(USE_RPI_CAM "Use Raspberry Pi Camera" OFF)

# ───── 외부 의존성 ─────
find_package(PkgConfig REQUIRED)

# GStreamer
pkg_check_modules(GST          REQUIRED IMPORTED_TARGET gstreamer-1.0)
pkg_check_modules(GST_APP      REQUIRED IMPORTED_TARGET gstreamer-app-1.0)
pkg_check_modules(GST_BASE     REQUIRED IMPORTED_TARGET gstreamer-base-1.0)
pkg_check_modules(GST_VIDEO    REQUIRED IMPORTED_TARGET gstreamer-video-1.0)
pkg_check_modules(GST_RTSP_SRV REQUIRED IMPORTED_TARGET gstreamer-rtsp-server-1.0)
pkg_check_modules(GIO REQUIRED gio-2.0)

# OpenCV (공식 모듈 사용)
find_package(OpenCV REQUIRED)

# ── 1) NCNN 찾기 ───────────────────────────────────────────────────────────────
# ncnnConfig.cmake 이 들어있는 경로를 지정
if(DEBUG)
    message(STATUS "set path to ncnnConfig.cmake for debug mode")
    set(ncnn_DIR "/home/veda/ncnn/build_debug/install/lib/cmake/ncnn" CACHE PATH "path to ncnnConfig.cmake")
else()
    message(STATUS "set path to ncnnConfig.cmake for release mode")
    set(ncnn_DIR "/home/veda/ncnn/build/install/lib/cmake/ncnn" CACHE PATH "path to ncnnConfig.cmake")
endif()

find_package(ncnn REQUIRED)


# ───── 실행 파일 ─────
file(GLOB SRC_ALL CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)   # src/ 이하 모든 cpp 자동 수집

# ───── 실행 파일 이름 설정 ─────
set(SUFFIX_LIST "")
if(USE_RPI_CAM)
    list(APPEND SUFFIX_LIST "rpicam")
endif()
if(DEBUG)
    list(APPEND SUFFIX_LIST "debug")
endif()

if(SUFFIX_LIST)
    list(JOIN SUFFIX_LIST "_" SUFFIX_STR)
    set(EXECUTABLE_SERVER "server_${SUFFIX_STR}")
else()
    set(EXECUTABLE_SERVER "server")
endif()

message(STATUS "Executable name: ${EXECUTABLE_SERVER}")

add_executable(${EXECUTABLE_SERVER} ${SRC_ALL})

# 헤더 경로 (자체 include/)
target_include_directories(${EXECUTABLE_SERVER} 
    PRIVATE 
    ${CMAKE_SOURCE_DIR}/include
    ${GIO_INCLUDE_DIRS}
)

# GStreamer - imported targets 덕분에 include·link 둘 다 한 번에 해결
target_link_libraries(${EXECUTABLE_SERVER}
    PRIVATE
        ncnn
        PkgConfig::GST
        PkgConfig::GST_APP
        PkgConfig::GST_BASE
        PkgConfig::GST_VIDEO
        PkgConfig::GST_RTSP_SRV
        ${GIO_LIBRARIES}
        ${OpenCV_LIBS}               # OpenCV는 imported target이 아니라 변수
        kissfft-float
        m
        ssl crypto
)

# ───── RTSP 서버용 인증서 생성 ─────
add_custom_command(
    OUTPUT rtsp_server.key rtsp_server.crt
    COMMAND ${CMAKE_COMMAND} -E echo "Generating RTSP over TLS key and certificate..."
    COMMAND openssl ecparam -genkey -name prime256v1 -out rtsp_server.key
    COMMAND openssl req -new -x509 -key rtsp_server.key -out rtsp_server.crt -days 365 -subj "/CN=localhost"
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Generating self-signed EC TLS certificate for RTSP server"
)

add_custom_target(generate_rtsp_cert ALL
    DEPENDS rtsp_server.key rtsp_server.crt
)

# ───── TCP 서버용 인증서 생성 ─────
add_custom_command(
    OUTPUT tcp_server.key tcp_server.crt
    COMMAND ${CMAKE_COMMAND} -E echo "Generating TCP server TLS key and certificate..."
    COMMAND openssl ecparam -genkey -name prime256v1 -out tcp_server.key
    COMMAND openssl req -new -x509 -key tcp_server.key -out tcp_server.crt -days 365
            -subj "/C=KR/ST=Seoul/L=Seoul/O=MyOrg/OU=Dev/CN=localhost"
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Generating self-signed EC TLS certificate for TCP server"
)

add_custom_target(generate_tcp_cert ALL
    DEPENDS tcp_server.key tcp_server.crt
)

# 컴파일 플래그
if(DEBUG)
    message(STATUS "Debug mode enabled: adding -g")
    target_compile_options(${EXECUTABLE_SERVER} PRIVATE -g)
    message(STATUS "Add DEBUG definition")
    target_compile_definitions(${EXECUTABLE_SERVER} 
        PRIVATE 
            DEBUG
            )
endif()

if(USE_RPI_CAM)
    message(STATUS "Using Raspberry Pi Camera")
    target_compile_definitions(${EXECUTABLE_SERVER} 
        PRIVATE 
            USE_RPI_CAM
            )
endif()