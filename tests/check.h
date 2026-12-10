#pragma once

#include <cstdlib>
#include <iostream>

// Test assertion that is never compiled out. Unlike assert(), it does not depend
// on NDEBUG, so the suite checks the same things in Release and Debug builds.
#define CHECK(condition)                                                      \
  do {                                                                        \
    if (!(condition)) {                                                       \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                   \
                << ": CHECK(" << #condition << ")" << std::endl;              \
      std::exit(1);                                                           \
    }                                                                         \
  } while (false)
