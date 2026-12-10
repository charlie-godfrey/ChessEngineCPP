# Writes the file INPUT as a byte array into the C++ source OUTPUT.
file(READ "${INPUT}" bytes HEX)
string(REGEX REPLACE "(..)" "0x\\1," bytes "${bytes}")
file(WRITE "${OUTPUT}" "#include <cstddef>
namespace aurora::nnue::detail {
extern const unsigned char kDefaultNetwork[];
extern const std::size_t kDefaultNetworkSize;
const unsigned char kDefaultNetwork[] = {${bytes}};
const std::size_t kDefaultNetworkSize = sizeof(kDefaultNetwork);
}
")
