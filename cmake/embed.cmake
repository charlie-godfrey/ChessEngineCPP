# Writes the C++ source OUTPUT that holds the file INPUT. With INCBIN the assembler
# reads the file itself; otherwise it becomes a byte array, five times its size as
# text, which takes a lot of memory to compile.
if(WINDOWS)
  set(section ".section .rdata,\\\"dr\\\"")
  set(leave ".text")
else()
  set(section ".pushsection .rodata")
  set(leave ".popsection")
endif()
if(INCBIN)
  set(data "
extern \"C\" const unsigned char aurora_default_network[];
extern \"C\" const unsigned char aurora_default_network_end[];
__asm__(\"${section}\\n\"
        \".balign 64\\n\"
        \".globl aurora_default_network\\n\"
        \".globl aurora_default_network_end\\n\"
        \"aurora_default_network:\\n\"
        \".incbin \\\"${INPUT}\\\"\\n\"
        \"aurora_default_network_end:\\n\"
        \"${leave}\\n\");
")
  set(begin "aurora_default_network")
  set(size "static_cast<std::size_t>(aurora_default_network_end - aurora_default_network)")
else()
  file(READ "${INPUT}" bytes HEX)
  string(REGEX REPLACE "(..)" "0x\\1," bytes "${bytes}")
  set(data "static const unsigned char kBytes[] = {${bytes}};\n")
  set(begin "kBytes")
  set(size "sizeof(kBytes)")
endif()
file(WRITE "${OUTPUT}" "#include <cstddef>
${data}
namespace aurora::nnue::detail {
extern const unsigned char* const kDefaultNetwork;
extern const std::size_t kDefaultNetworkSize;
const unsigned char* const kDefaultNetwork = ${begin};
const std::size_t kDefaultNetworkSize = ${size};
}
")
