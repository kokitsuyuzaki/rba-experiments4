"""Minimal reader for Affymetrix GCOS (XDA) CHP expression files: probe set names and MAS 5.0 Signal."""
import struct
import numpy as np

def _str(f): return f.read(struct.unpack("<i", f.read(4))[0]).decode("latin-1")
def read_chp(path):
    with open(path, "rb") as f:
        magic = _str(f)
        assert magic == "GeneChip Sequence File", magic
        ver, = struct.unpack("<i", f.read(4)); assert ver in (1, 2), ver
        _str(f); _str(f); _str(f)                                    # file type, algorithm, parameters string block
        cols, rows, nsets, nqc, assay = struct.unpack("<iiiii", f.read(20))
        prog = _str(f)
        names, vals = [], []
        for _ in range(nsets):
            name = _str(f); _str(f)                                  # probe set name, then per-set type string
            kind, = struct.unpack("<B", f.read(1))
            npairs, = struct.unpack("<i", f.read(4))
            if kind == 0:                                            # expression analysis entry
                det, = struct.unpack("<B", f.read(1))
                detp, signal, nprobe = struct.unpack("<fff", f.read(12))
                struct.unpack("<fffffff", f.read(28))                # background/noise and additional statistics
                names.append(name); vals.append(signal)
            else: raise ValueError(f"unsupported entry type {kind}")
    return names, np.array(vals, float), dict(rows=rows, cols=cols, n_sets=nsets, program=prog, version=ver)
