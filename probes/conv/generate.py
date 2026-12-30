#!/usr/bin/env python3
"""Writes the CONV probes: a kernel, its inputs, and the output that a correct unit gives.

usage: generate.py <directory with ax-tinyc> <directory with the variants of ax-tinyc> <out>

A variant is a build of ax-tinyc with other limits: `wide` has no bank limit, and `half` also has
64 outputs in a product. Each row of the activations but the last 8 has one value that is not zero,
so an output is one weight times its scale.
"""
import os
import struct
import subprocess
import sys

TABLE = [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7]
FP4 = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
DENSE_ROWS = 8


def s4(code):
    return code - 16 if code > 7 else code


def fp4(code):
    return -FP4[code - 8] if code > 7 else FP4[code]


def fp8(byte):
    mantissa, exponent = byte & 7, byte >> 3 & 15
    return mantissa * 2.0**-9 if exponent == 0 else (1 + mantissa / 8) * 2.0 ** (exponent - 7)


def scale_code(output, group, product):
    return (output * 3 + group * 5 + product * 7) % 32


SCALES = {
    "fp8": lambda c: (bytes([0x28 + c]), fp8(0x28 + c)),
    "bf16": lambda c: (struct.pack("<f", 1 + c / 32)[2:], 1 + c / 32),
    "fp32": lambda c: (struct.pack("<f", 1 + c / 32), 1 + c / 32),
    "e8m0": lambda c: (bytes([127 - 4 + c % 8]), 2.0 ** (c % 8 - 4)),
}


class Probe:
    def __init__(self, name, op, inputs, group, scale, expect, note, **more):
        self.name, self.op, self.inputs, self.group = name, op, inputs, group
        self.scale, self.expect, self.note = scale, expect, note
        self.outputs = more.get("outputs", 128)
        self.products = more.get("products", 3)
        self.compiler = more.get("compiler", "")
        # Two groups that have their scales next to each other for each output.
        self.joined = more.get("joined", 1)
        self.patch = more.get("patch", {})
        self.s8 = op.startswith("s8")
        self.block = more.get("block", 32 if self.s8 or "fp4" in op else 16)
        self.weight = fp4 if "fp4" in op else s4
        self.rows = max(16, inputs // self.block) + DENSE_ROWS

    def activation(self, row, column):
        hot = self.rows - DENSE_ROWS
        if row < hot:
            return int(column == (row * self.block + row * 7 % self.block) % self.inputs)
        return (row * 7 + column * 3) % 5 - 2

    @staticmethod
    def code(output, column, product):
        return (output * 5 + column * 3 + column // 16 * 7 + product * 11) % 16

    def params_bytes(self):
        size = len(SCALES[self.scale](0)[0])
        return self.outputs * (4 + self.inputs // self.group * size)

    def params(self, product):
        groups = self.inputs // self.group
        data = [bytes(4 * self.outputs)]
        for first in range(0, groups, self.joined):
            for output in range(self.outputs):
                for group in range(first, first + self.joined):
                    data.append(SCALES[self.scale](scale_code(output, group, product))[0])
        return b"".join(data)

    def source(self):
        rows, inputs, outputs, products = self.rows, self.inputs, self.outputs, self.products
        element = "s8" if self.s8 else "bf16"
        weights = "fp4" if "fp4" in self.op else "s4"
        return f"""kernel {self.name}
input a {element}[{rows}, {inputs}]
input w {weights}[{products * outputs}, {inputs}]
input params u8[{products}, {self.params_bytes()}]
output out fp32[{products}, {rows}, {outputs}]
segment {{
    x = load a
    weights = load w
    ps = load params
    buffer y[{products}] fp32[{rows}, {outputs}]
    for p in 0..{products} {{
        y[p][:] = conv.{self.op}(x, weights[{outputs} * p..+{outputs}], ps[p]) on conv[0]
    }}
    for p in 0..{products} {{
        out[p] = store y[p]
    }}
}}
"""

    def write(self, compilers, root):
        path = os.path.join(root, self.name)
        os.makedirs(path, exist_ok=True)

        def put(name, data):
            with open(os.path.join(path, name), "wb") as file:
                file.write(data)

        put("kernel.axk", self.source().encode())
        compiler = os.path.join(compilers[self.compiler], "ax-tinyc")
        text = os.path.join(path, "kernel.asm")
        subprocess.run([compiler, "build", os.path.join(path, "kernel.axk"), text], check=True)
        if self.patch:
            with open(text) as file:
                source = file.read()
            for old, new in self.patch.items():
                if old not in source:
                    sys.exit(f"{self.name} has no {old}")
                source = source.replace(old, new)
            put("kernel.asm", source.encode())
        rows, inputs = self.rows, self.inputs
        activations = [[self.activation(r, c) for c in range(inputs)] for r in range(rows)]
        if self.s8:
            put("in_a.bin", b"".join(struct.pack(f"<{inputs}b", *row) for row in activations))
        else:
            put("in_a.bin", b"".join(struct.pack("<f", v)[2:] for r in activations for v in r))
        weights, out = bytearray(), []
        for product in range(self.products):
            values = []
            for output in range(self.outputs):
                codes = [self.code(output, c, product) for c in range(inputs)]
                weights += bytes(a | b << 4 for a, b in zip(codes[::2], codes[1::2]))
                scales = [
                    SCALES[self.scale](scale_code(output, g, product))[1]
                    for g in range(inputs // self.group)
                ]
                values.append([self.weight(c) * scales[k // self.group] for k, c in enumerate(codes)])
            for row in activations:
                used = [(k, a) for k, a in enumerate(row) if a]
                out += [sum(a * line[k] for k, a in used) for line in values]
        put("in_w.bin", bytes(weights))
        put("in_params.bin", b"".join(self.params(p) for p in range(self.products)))
        put("out_out.fp32.bin", struct.pack(f"<{len(out)}f", *out))


PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"


def table(name, inputs, expect, note, op="g128_fp8", group=128, scale="fp8", **more):
    return Probe(name, op, inputs, group, scale, expect, note, **more)


PROBES = [
    Probe("control_nvfp4", "nvfp4", 512, 16, "fp8", PASS,
          "control: NVFP4, 512 inputs, scales in the order of the unit", joined=2),
    Probe("s8_g128_fp8", "s8_g128_fp8", 1536, 128, "fp8", PASS,
          "S8 activations, S4 weights, an FP8 scale for each 128: output of our compiler"),
    Probe("s8_g64_fp8", "s8_g64_fp8", 1536, 64, "fp8", PASS, "the same with groups of 64"),
    Probe("nvfp4_12800", "nvfp4", 1536, 16, "fp8", PASS,
          "NVFP4 with 12800 bytes of parameters and 48 blocks, scales in the order of the unit",
          joined=2),
    table("params_4608", 512, PASS, "32 blocks, 4608 bytes of parameters", "g16_fp8", 16),
    table("params_8704", 512, PASS, "32 blocks, 8704 bytes of parameters", "g16_bf16", 16, "bf16"),
    table("params_10752", 320, UNKNOWN, "20 blocks, 10752 bytes of parameters", "g16_fp32", 16,
          "fp32"),
    table("params_12800", 384, UNKNOWN, "24 blocks, 12800 bytes of parameters", "g16_fp32", 16,
          "fp32"),
    table("params_16896", 512, UNKNOWN, "32 blocks, 16896 bytes of parameters", "g16_fp32", 16,
          "fp32"),
    table("params_25088", 768, UNKNOWN, "48 blocks, 25088 bytes of parameters", "g16_fp32", 16,
          "fp32"),
    table("blocks_32", 512, PASS, "table weights, 32 input blocks, 1024 bytes of parameters"),
    table("blocks_48", 768, PASS, "table weights, 48 input blocks (384 pairs of blocks)"),
    table("blocks_56", 896, FAIL, "table weights, 56 input blocks (448 pairs)", compiler="wide"),
    table("blocks_64", 1024, FAIL, "table weights, 64 input blocks (512 pairs)", compiler="wide"),
    table("blocks_96", 1536, FAIL, "table weights, 96 input blocks (768 pairs)", compiler="wide"),
    table("blocks_96_one_product", 1536, UNKNOWN,
          "96 input blocks, but only one product: can one product use both banks",
          compiler="wide", products=1),
    table("half_blocks_32", 512, UNKNOWN, "64 outputs, 32 input blocks (128 pairs)",
          compiler="half", outputs=64),
    table("half_blocks_96", 1536, UNKNOWN,
          "64 outputs, 96 input blocks (384 pairs): passes if the limit is on pairs, and fails if "
          "it is on input blocks", compiler="half", outputs=64),
    Probe("s8_blocks_52", "s8_g128_fp8", 1664, 128, "fp8", FAIL,
          "S8 activations, 52 input blocks of 32 (416 pairs)", compiler="wide"),
    Probe("mxfp4", "mxfp4", 512, 32, "e8m0", PASS,
          "MXFP4: weight type 12, groups of 32, E8M0 scales, scales of all outputs together"),
    Probe("mxfp4_1536", "mxfp4", 1536, 32, "e8m0", UNKNOWN, "MXFP4 with 48 input blocks"),
    Probe("s8_g32_fp8", "s8_g32_fp8", 512, 32, "fp8", UNKNOWN,
          "S8 activations, S4 weights, groups of 32"),
    Probe("s8_g16_fp8", "s8_g16_fp8", 512, 16, "fp8", UNKNOWN,
          "S8 activations, S4 weights, groups of 16: do the scales have the NVFP4 order", joined=2),
]


def main():
    base, variants, root = sys.argv[1:]
    compilers = {"": base}
    for name in ("wide", "half"):
        compilers[name] = os.path.join(variants, name)
    lines = ["order\tprobe\tprediction\tinputs\toutputs\tproducts\tparameter bytes\tnote"]
    for index, probe in enumerate(PROBES, 1):
        probe.name = f"p{index:02}_{probe.name}"
        probe.write(compilers, root)
        sizes = (probe.inputs, probe.outputs, probe.products, probe.params_bytes())
        fields = (index, probe.name, probe.expect, *sizes, probe.note)
        lines.append("\t".join(map(str, fields)))
    with open(os.path.join(root, "MANIFEST.tsv"), "w") as file:
        file.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
