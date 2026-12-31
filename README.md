# open-ax8860

A kernel language, compiler and simulator for the Axera AX8860P (Neutron v7), in pure Rust. You do not need the vendor compiler or a board to write, test and time a kernel.

```
# y = silu(a) * b
kernel swiglu

param n_cores = 4 in [1, 4]
param rows = 256 in 1..=65536
param width = 2048 in 16..=8192 step 16
param block = 16 in 1..=64    # rows in one load

cores n_cores
input a bf16[rows, width]
input b bf16[rows, width]
output y bf16[rows, width]
const silu = teng.silu_table()

let blocks = rows / (cores * block)
assert blocks * cores * block == rows, "each core needs full blocks"

segment {
    table = load silu
    for i in 0..blocks {
        let here = (core * blocks + i) * block..+block
        xa = load a[here, :] on sdma[0]
        xb = load b[here, :] on sdma[1]
        gate = teng.silu(table, xa)
        result = teng.mul(gate, xb)
        y[here, :] = store result
    }
}
```

This is a complete kernel. The compiler gives each value its place in OCM, starts each job as soon as its data is there, and makes the cores and units wait for each other.

## Crates
- `ax-tinyc`: compiler, assembler and disassembler for `.axmodel` files
- `ax-sim`: simulator for the results and the time of a kernel, with a server for programs that use the vendor runtime
- `ax-client`: the C functions of the vendor runtime, for programs that use the `ax-sim` server
- `ax-bench`: benchmark and correctness test on a device
- `ax-prof`: use reports and timelines

## Build & Test
```sh
cargo test
cargo build --release
```

## Usage
```sh
ax-tinyc build kernel.axk kernel.axmodel -D batch=8   # compile a kernel
ax-tinyc params kernel.axk                            # list its parameters
ax-sim kernel.axmodel                                 # predict its time
ax-bench kernel.axmodel 200                           # measure its time on a device
```

## The Language

**Parameters are knobs.** A `param` has a default and its valid values, and `-D` sets it. You tune a kernel without a change to its code:

```sh
ax-tinyc build ax-bench/kernels/swiglu.axk swiglu.axmodel -D block=4
ax-sim swiglu.axmodel
```

| `n_cores` | `block` | Predicted time on the cores |
|---:|---:|---:|
| 1 | 16 | 125 us |
| 4 | 1 | 59 us |
| 4 | 4 | 39 us |
| 4 | 16 | 34 us |

**Shapes are checked.** Tensors have a type and a shape, and slices are `[from..to]` or `[from..+length]`. An error has the line and the reason:

```text
swiglu.axk: line 25: an operand is bf16[16, 8], but this job needs bf16[16, 2048]
```

**You choose how close to the hardware you are.** For `teng.mul(a, b)` the compiler selects a vector unit, and `teng.mul(a, b) on teng[0]` uses the first one. The compiler unrolls loops and resolves `if`, `let` and `def`, so a segment has no branches on the device.

**Chips talk to each other in the same language.** `tensor@chip` is the memory of another chip, and signals put the steps in order:

```
# Two chips: each one gets the sum of the data of both.
kernel pair_sum

param rank = 0 in 0..=1
param size = 5120 in 16..=1048576 step 16

input mine bf16[size]
output sum bf16[size]
chip rank
signal ready
signal done
let peer = 1 - rank

channel 0 {
    post ready@peer = 1             # my data is ready
    await ready >= 1                # wait for the data of the other chip
    post ready = 0
    sum[:] = link.add(mine@peer, mine)
    post done@peer = 1              # I do not read your data any more
    await done >= 1
    post done = 0
}
```

**Kernels can stay on the device.** A `resident` block puts complete kernels in one image. The host writes a few words to start one of them, without a new launch:

```
kernel server
cores 4
resident {
    run one  = "swiglu.axk" (rows = 64, width = 2048)
    run many = "swiglu.axk" (rows = 1024, width = 2048)
}
```

`ax-tinyc commands` lists the words and the tensors of each command.

**A kernel can be one file.** `ax-tinyc flatten` puts a kernel, the files that it includes and the values of its parameters in one `.axk` file. The first line has the values, such as `kernel swiglu (rows = 64, width = 2048)`.

## Example Kernels

| Kernel | Shows |
|---|---|
| [`swiglu.axk`](ax-bench/kernels/swiglu.axk) | The kernel at the top of this page |
| [`silu_gate_nvfp4.axk`](ax-bench/kernels/silu_gate_nvfp4.axk) | The same function on the results of a product with FP4 weights |
| [`matmul_nvfp4.axk`](ax-bench/kernels/matmul_nvfp4.axk) | A product with FP4 weights on 1 or 4 cores. [`matmul.axk`](ax-bench/kernels/matmul.axk) has its loops |
| [`experts_nvfp4.axk`](ax-bench/kernels/experts_nvfp4.axk) | Gated experts that run on different cores, and the sum of their results |
| [`echo.axk`](ax-bench/kernels/echo.axk) | A kernel that stays on the device and waits for the host |
| [`all_reduce_exchange.axk`](ax-bench/kernels/all_reduce_exchange.axk) | A sum over several chips |
| [`matmul_all_reduce.axk`](ax-bench/kernels/matmul_all_reduce.axk) | A product and a sum over several chips in one launch |
| [`resident_matmul_all_reduce.axk`](ax-bench/kernels/resident_matmul_all_reduce.axk) | A `resident` block that keeps other kernels on the chips as commands |

A kernel for several chips needs the addresses of the other chips. Build it to an `.asm` file, and give the addresses to `ax-tinyc asm`.

## Neutron v7 Dispatcher ISA (64-bit LE words)
Opcodes (`bits[7:0]`):

| Op | Name | Description |
|---:|---|---|
| `0` | `NOP` | No operation |
| `161` (`0xa1`) | `LDI` | Load immediate into EU/dispatcher register (`0x000700a1..0x000e00a1` = `CONV weight_lut0..7`) |
| `162` (`0xa2`) | `SYNC` | Synchronize EU completion |
| `163` (`0xa3`) | `WAIT` | Wait on EU/event mask |
| `164` (`0xa4`) | `SLEEP` | Sleep cycles |
| `165` (`0xa5`) | `JUMP` | Unconditional branch |
| `166` (`0xa6`) | `BRANCH_Z` | Branch if zero |
| `167` (`0xa7`) | `LDM` | Load from memory |
| `168` (`0xa8`) | `MV` | Move register |
| `169` (`0xa9`) | `INTERRUPT` | Raise interrupt |
| `170` (`0xaa`) | `WAIT_AUTH` | Wait on auth/semaphore token |
| `171` (`0xab`) | `ADD` | Set/add immediate or GPR (`SetImm=0`, `AddImm=1`, `SetGprAndImm=2`, `AddGpr=3`) |
| `172` (`0xac`) | `STM` | Store to memory |
| `173` (`0xad`) | `EXIT` | Terminate program |
| `174` (`0xae`) | `BARRIER` | Cross-core barrier |
| `175` (`0xaf`) | `SEMAPHORE` | Signal/wait semaphore |

## Execution Units (`EuId`)
`0=DISP`, `1..4=CONV0..3`, `5..8=TENG0..3`, `9..10=SDMA0..1`, `11..14=DAU0..3`, `15=CF0`.

## Key Descriptor Offsets (verified vs `axnn-9.0`)
- **`CONV` (`460 B`)**: `load_weight_en=0x148`, `weight_lut0..7=0x154..0x173` (`8×u32` LE; 16 × `FP8_E4M3` in low bytes of each `u16` lane, order `[-8..-1, 0..7]`)
  - Default `S4`: `[0x00ce00d0, 0x00ca00cc, 0x00c400c8, 0x00b800c0, 0x00380000, 0x00440040, 0x004a0048, 0x004e004c]`
  - `NF4 * 8.0`: `[0x00cb00d0, 0x00c500c8, 0x00bc00c1, 0x000000b4, 0x003a0032, 0x00430040, 0x00490046, 0x0050004c]`
- **`SDMA` (`376 B`)**: `df_dec_en=0x0bc`, `hfm_dec_en=0x0bf`, `hfm_fetch_en=0x0c0`, `hfm_fp8_flag=0x0d8`, `hfm_num_total=0x0dc` (`u32` LE; keep `1024`/desc to avoid timeout)
- **`TENG` (`828 B`)**: `lut_fetch_en=0x1f0`, `lut_calc_en=0x1f1`

## Container Note
Serialized `.axmodel` files wrap the 64-bit `(reg, val)` command stream with LZ byte-stream compression around zero bytes. Do not pass `tbl[3]=0xff` to `hfm_dec`; defer `SIGTERM`/`SIGINT` around `AX_ENGINE_RunSync` (`pthread_sigmask`) to avoid `0x80060087` driver wedges.
