#!/usr/bin/env python3
"""Shows which input blocks of a probe are wrong.

usage: compare.py <probe directory> <output from the chip>

A row of the output is for one input block. The last 8 rows use all inputs. The columns `other` count
the wrong values that are correct for another product or another row, which shows weights or
scales in the wrong place.
"""
import struct
import sys
from pathlib import Path


def ranges(numbers):
    parts = []
    for number in numbers:
        if parts and parts[-1][1] == number - 1:
            parts[-1][1] = number
        else:
            parts.append([number, number])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in parts) or "none"


def main():
    probe, path = Path(sys.argv[1]), sys.argv[2]
    lines = (probe.parent / "MANIFEST.tsv").read_text().splitlines()
    names = lines[0].split("\t")
    fields = [dict(zip(names, line.split("\t"))) for line in lines[1:]]
    field = next(f for f in fields if f["probe"] == probe.resolve().name)
    outputs, products = int(field["outputs"]), int(field["products"])

    def read(file):
        data = Path(file).read_bytes()
        return struct.unpack(f"<{len(data) // 4}f", data)

    want, got = read(probe / "out_out.fp32.bin"), read(path)
    if len(want) != len(got):
        sys.exit(f"{path} has {len(got)} values, not {len(want)}")
    rows = len(want) // outputs // products

    def at(values, product, row, output):
        return values[(product * rows + row) * outputs + output]

    print("product\tequal\twrong rows\twrong outputs\tother product\tother row")
    for product in range(products):
        cells = [(r, o) for r in range(rows) for o in range(outputs)]
        wrong = [c for c in cells if at(want, product, *c) != at(got, product, *c)]
        counts = [0, 0]
        for row, output in wrong:
            value = at(got, product, row, output)
            others = (at(want, p, row, output) for p in range(products) if p != product)
            counts[0] += value in others
            counts[1] += value in (at(want, product, r, output) for r in range(rows) if r != row)
        equal = f"{len(cells) - len(wrong)}/{len(cells)}"
        used = [ranges(sorted({c[i] for c in wrong})) for i in (0, 1)]
        print(product, equal, *used, *counts, sep="\t")


if __name__ == "__main__":
    main()
