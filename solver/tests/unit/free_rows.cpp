// Check the public raw parser against explicit row coordinates before replay.
#include "../../include/ihpr/input.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <unistd.h>

static int load(const char* rows, const char* tail, CCFile& f) {
    char name[] = "free-rows-XXXXXX";
    int fd = mkstemp(name);
    assert(fd >= 0);
    FILE* out = fdopen(fd, "w");
    assert(out);
    fprintf(out, "NAME test\nROWS\n%sCOLUMNS\n x obj 3 low 1\n x rim 9 eq 2\n"
                 " y more 8 low -1\n y obj 5\nRHS\n b rim 7 low 4\n b eq 2 obj -1\n%sENDATA\n", rows, tail);
    assert(!fclose(out));
    int rc = cc_file_read(name, &f);
    assert(!unlink(name));
    return rc;
}

int main() {
    CCFile f{};
    const char* rows = " G low\n N obj\n N rim\n E eq\n N more\n";
    assert(!load(rows, "", f));
    const auto& m = f.cards;
    const auto& a = m.AT;
    assert(a.nrow == 2 && a.ncol == 2 && a.nnz == 3);
    assert(m.c[0] == 3 && m.c[1] == 5 && m.obj_constant == 1);
    assert(m.AL[0] == 4 && m.AU[0] == INFINITY && m.AL[1] == 2 && m.AU[1] == 2);
    assert(a.row_ptr[1] == 2 && a.row_ptr[2] == 3);
    assert(a.col_ind[0] == 0 && a.col_ind[1] == 1 && a.col_ind[2] == 0);
    assert(a.values[0] == 1 && a.values[1] == 2 && a.values[2] == -1);
    cc_file_release(&f);
    assert(load(rows, "QCMATRIX rim\n x x 1\n", f));
    assert(load(rows, "RANGES\n r more 1\n", f));
    assert(load(" N obj\n N rim\n E low\n E eq\n N rim\n N more\n", "", f));
    assert(load(" N obj\n N rim\n E low\n E eq\n", "", f));
    assert(load(" N obj\n N rim\n E low\n X eq\n N more\n", "", f));
    puts("Free-row parser checks passed");
}
