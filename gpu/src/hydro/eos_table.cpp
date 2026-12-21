#include "hydro/eos_table.h"
#include <cstdio>
#include <cstring>

namespace epos4gpu {

// Layout written by src/MS/eosconvert.cpp (patch 0001): 16-byte magic,
// int ne, nn, double B, volex0, delta0, aaa, bbb, emax, e0, then egrid[ne],
// ngrid[ne*nn], pre, T, mub, muq, mus [ne*nn^3 each].
bool EoSTable::loadBinary(const std::string& path, std::string* err) {
  static const char magic[16] = "EPOS4EOS3F-BIN1";
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) { if (err) *err = "cannot open " + path; return false; }
  auto fail = [&](const char* what) { if (err) *err = path + ": " + what; std::fclose(fp); return false; };
  char m[16];
  int dims[2];
  double hdr[7];
  if (std::fread(m, 1, 16, fp) != 16 || std::memcmp(m, magic, 16) != 0) return fail("not a binary eos3f table");
  if (std::fread(dims, sizeof(int), 2, fp) != 2 || std::fread(hdr, sizeof(double), 7, fp) != 7)
    return fail("truncated header");
  ne = dims[0]; nn = dims[1];
  if (ne < 2 || nn < 2) return fail("bad dimensions");
  B = hdr[0]; volex0 = hdr[1]; delta0 = hdr[2]; aaa = hdr[3]; bbb = hdr[4]; emax = hdr[5]; e0 = hdr[6];
  const size_t npts = (size_t)ne * nn * nn * nn;
  egrid.resize(ne); ngrid.resize((size_t)ne * nn);
  pre.resize(npts); T.resize(npts); mub.resize(npts); muq.resize(npts); mus.resize(npts);
  for (std::vector<double>* v : {&egrid, &ngrid, &pre, &T, &mub, &muq, &mus})
    if (std::fread(v->data(), sizeof(double), v->size(), fp) != v->size()) return fail("truncated arrays");
  if (std::fgetc(fp) != EOF) return fail("trailing bytes");
  std::fclose(fp);
  // The warm-started bracket search (eos3f.h, bracketWalk) needs non-decreasing grids
  for (int i = 0; i + 1 < ne; i++)
    if (!(egrid[i] <= egrid[i + 1])) { if (err) *err = path + ": energy grid not increasing"; return false; }
  for (int i = 0; i < ne; i++)
    for (int k = 0; k + 1 < nn; k++)
      if (!(ngrid[(size_t)i * nn + k] <= ngrid[(size_t)i * nn + k + 1])) {
        if (err) *err = path + ": density grid not increasing";
        return false;
      }
  // EoS3f applies this clamp when it loads either table format
  for (double& p : pre)
    if (p < 1e-18) p = 0.;
  return true;
}

}  // namespace epos4gpu
