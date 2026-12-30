#pragma once

namespace aurora {

// Starts fetching the cache line at `p`.
// Written as assembler because GCC takes a function that only prefetches for one that does
// nothing, and drops the calls to it.
inline void prefetchLine(const void* p) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  __asm__ volatile("prefetcht0 %0" : : "m"(*static_cast<const char*>(p)));
#elif defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p, 0, 3);
#else
  (void)p;
#endif
}

}  // namespace aurora
