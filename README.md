# tessera-ax6680

Pure-Rust descriptor encoder, patcher, simulator, and benchmark harness for Axera AX8860P (Neutron v7).

## Crates
- `ax-tinyc`: 64-bit dispatcher ISA encoder + `CONV`/`SDMA`/`TENG` descriptor patcher
- `ax-sim`: behavioral simulator (`CONV weight_lut0..7` FP8_E4M3, `SDMA hfm_dec`)
- `ax-bench`: zero-Python `libax_engine.so` / `libax_sys.so` latency harness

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
ax-bench <model.axmodel> --iters 200 --warmup 20
```

## Example Kernels
Kernels are written in `.axk` files. The examples are in [`ax-bench/kernels/`](ax-bench/kernels/):

| Kernel | Shows |
|---|---|
| [`silu_gate_nvfp4.axk`](ax-bench/kernels/silu_gate_nvfp4.axk) | The shortest complete kernel: load, product, activation, store |
| [`matmul_nvfp4.axk`](ax-bench/kernels/matmul_nvfp4.axk) | A product with FP4 weights on 1 or 4 cores. [`matmul.axk`](ax-bench/kernels/matmul.axk) has its loops |
| [`experts_nvfp4.axk`](ax-bench/kernels/experts_nvfp4.axk) | Gated experts that run on different cores, and the sum of their results |
| [`echo.axk`](ax-bench/kernels/echo.axk) | A kernel that stays on the device and waits for the host |
| [`all_reduce_exchange.axk`](ax-bench/kernels/all_reduce_exchange.axk) | A sum over several chips |
| [`matmul_all_reduce.axk`](ax-bench/kernels/matmul_all_reduce.axk) | A product and a sum over several chips in one launch |
| [`resident_matmul_all_reduce.axk`](ax-bench/kernels/resident_matmul_all_reduce.axk) | A `resident` block that keeps other kernels on the chips as commands |

```sh
ax-tinyc build ax-bench/kernels/matmul_nvfp4.axk matmul.axmodel -D n_cores=4 -D batch=8
ax-sim matmul.axmodel
```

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
