# SPDX-FileCopyrightText: 2026 Chisomo Banzi
# SPDX-License-Identifier: Apache-2.0
#
# The Python module, built inside Cycles' own CMake tree so it links exactly
# what the standalone `cycles` app links. Cycles' src/app/CMakeLists.txt adds
# this directory (see ../patches/cycles-app-hook.patch), and LIB is defined
# there.

find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_serpcycles serpcycles.cpp)
target_include_directories(_serpcycles PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(_serpcycles PRIVATE ${LIB})

# Blender's prebuilt shared libraries (OpenImageIO, Embree, OIDN, TBB, ...)
# each look for their own dependencies only beside themselves ($ORIGIN),
# so they have to sit in one folder, the way Cycles installs them: the
# module goes in <prefix>/serpcycles and looks in <prefix>/lib.
set_target_properties(_serpcycles PROPERTIES
  INSTALL_RPATH "\$ORIGIN/../${PLATFORM_LIB_INSTALL_DIR}"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/serpcycles")
install(TARGETS _serpcycles LIBRARY DESTINATION serpcycles)
cycles_install_libraries(_serpcycles)
