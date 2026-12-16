#include <deep_ep/common/compiled.cuh>
#include "csrc/buffers/magic.hpp"
PYBIND11_MODULE(deep_ep_magic_lsa_C, module) {
  pybind11::module_::import("deep_ep._C");
  deep_ep::magic::register_apis(module);
}
