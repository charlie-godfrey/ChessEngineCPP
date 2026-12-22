#pragma once

#include <cstddef>
#include <memory>
#include <new>
#include <type_traits>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace aurora {

// Memory for big tables that are read at scattered addresses. With 2 MB pages the
// processor finds an address without a page walk far more often. The system may
// decline, and then this is ordinary memory.
constexpr std::size_t kLargePage = std::size_t{2} << 20;

struct LargePageDelete {
  template <typename T>
  void operator()(T* memory) const {
    static_assert(std::is_trivially_destructible_v<T>);
    ::operator delete(const_cast<std::remove_const_t<T>*>(memory), std::align_val_t{kLargePage});
  }
};

template <typename T>
using LargePagePtr = std::unique_ptr<T, LargePageDelete>;  // T may be an array type.

// Uninitialised memory, on large pages where the system offers them. Throws
// std::bad_alloc like new.
inline void* allocateLargePages(std::size_t bytes) {
  bytes = (bytes + kLargePage - 1) / kLargePage * kLargePage;
  void* memory = ::operator new(bytes, std::align_val_t{kLargePage});
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  (void)madvise(memory, bytes, MADV_HUGEPAGE);  // Only a hint.
#endif
  return memory;
}

// For a std::vector on large pages.
template <typename T>
struct LargePageAllocator {
  using value_type = T;
  LargePageAllocator() = default;
  template <typename U>
  LargePageAllocator(const LargePageAllocator<U>&) {}
  T* allocate(std::size_t count) {
    return static_cast<T*>(allocateLargePages(count * sizeof(T)));
  }
  void deallocate(T* memory, std::size_t) {
    ::operator delete(memory, std::align_val_t{kLargePage});
  }
  friend bool operator==(const LargePageAllocator&, const LargePageAllocator&) { return true; }
};

template <typename T>
using LargePageVector = std::vector<T, LargePageAllocator<T>>;

}  // namespace aurora
