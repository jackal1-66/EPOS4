// Host-side owner of the EoS3f tables, loaded from the binary table that
// patches/epos4/0001-eos-binary-table.patch generates at build time
// (eos4f.eosb). The loaded arrays are those of an EoS3f object: same values,
// same element order, same small-pressure clamp.
#pragma once
#include <string>
#include <vector>
#include "hydro/eos3f.h"

namespace epos4gpu {

struct EoSTable {
  int ne = 0, nn = 0;
  double B = 0, volex0 = 0, delta0 = 0, aaa = 0, bbb = 0, emax = 0, e0 = 0;
  std::vector<double> egrid, ngrid, T, pre, mub, muq, mus;

  // Returns false and sets *err on failure.
  bool loadBinary(const std::string& path, std::string* err);
  EoSTableView view() const {
    return EoSTableView{ne, nn, egrid.data(), ngrid.data(), T.data(), pre.data(),
                        mub.data(), muq.data(), mus.data()};
  }
  size_t bytes() const {
    return sizeof(double) * (egrid.size() + ngrid.size() + 5 * T.size());
  }
};

}  // namespace epos4gpu
