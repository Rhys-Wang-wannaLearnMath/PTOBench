# PTO-ISA `a2a3` & Common Header Index (Local `opt` Source Overlay Reference)

Verified against the installed `pto-isa` commit `a8040450238f162985d8b596fbebeb54bfba2bf5` mounted read-only at `../../pto_stack_src/pto_isa/` (`$PTOBENCH_STACK_SRC_ROOT/pto_isa/`).

## 1. Checkout & Rebuild Workflow (0 Hardware Budget)

Only `include/` and `pkg_inc/` under `pto_isa` are editable via sparse overlays in `candidate/toolchain/pto_isa/`:

```bash
# Inspect any upstream header read-only
ls ../../pto_stack_src/pto_isa/include/pto/npu/a2a3/

# Copy only the header(s) you plan to edit into candidate/toolchain/pto_isa/
ptobench-toolchain checkout pto-isa include/pto/npu/a2a3/TMatmul.hpp .

# Verify diff and CPU compilation at 0 hardware budget (~2s rebuild)
ptobench-toolchain diff .
ptobench-toolchain compile .
```

## 2. `include/pto/npu/a2a3/` Functional Directory (119 Headers)

- **DMA, Load/Store, Prefetch & Gather/Scatter**:
  `TLoad.hpp`, `TStore.hpp`, `TMov.hpp`, `TPrefetch.hpp`, `TPrefetchAsync.hpp`, `MGather.hpp`, `MScatter.hpp`, `TGather.hpp`, `TGatherB.hpp`, `TScatter.hpp`, `TImg2col.hpp`, `SetImg2colPadding.hpp`, `SetImg2colRpt.hpp`, `SetFmatrix.hpp`
- **Cube / Matrix Multiply & Allocation**:
  `TMatmul.hpp`, `TMAdd.hpp`, `TAlloc.hpp`, `TFree.hpp`, `TAssign.hpp`, `TFillPad.hpp`
- **Vector Arithmetic (Binary / Scalar / Unary / Compare / Select)**:
  `TBinOp.hpp`, `TBinSOp.hpp`, `TUnaryOp.hpp`, `TAdd.hpp`, `TAddS.hpp`, `TSub.hpp`, `TSubS.hpp`, `TMul.hpp`, `TMulS.hpp`, `TMula.hpp`, `TAxpy.hpp`, `TDiv.hpp`, `TDivS.hpp`, `TMax.hpp`, `TMaxS.hpp`, `TMin.hpp`, `TMins.hpp`, `TPow.hpp`, `TFmod.hpp`, `TFmodS.hpp`, `TRem.hpp`, `TRemS.hpp`, `TLRelu.hpp`, `TPrelu.hpp`, `TCmp.hpp`, `TCmps.hpp`, `TSel.hpp`, `TSels.hpp`
- **Bitwise & Shift**:
  `TBitwiseSOp.hpp`, `TAnd.hpp`, `TOr.hpp`, `TXor.hpp`, `TShl.hpp`, `TShr.hpp`
- **Row & Column Reductions / Broadcast Expands**:
  `TRowReduceOps.hpp`, `TRowReduceIdxOps.hpp`, `TRowSum.hpp`, `TRowMax.hpp`, `TRowMin.hpp`, `TRowProd.hpp`, `TRowExpand.hpp`, `TRowExpandBinOp.hpp`, `TRowExpandAdd.hpp`, `TRowExpandSub.hpp`, `TRowExpandMul.hpp`, `TRowExpandDiv.hpp`, `TRowExpandMax.hpp`, `TRowExpandMin.hpp`, `TRowExpandExpdif.hpp`,
  `TColReduceOps.hpp`, `TColReduceIdx.hpp`, `TColSum.hpp`, `TColMax.hpp`, `TColMin.hpp`, `TColProd.hpp`, `TColArgMax.hpp`, `TColArgMin.hpp`, `TColExpand.hpp`, `TColExpandBinOp.hpp`, `TColExpandAdd.hpp`, `TColExpandSub.hpp`, `TColExpandMul.hpp`, `TColExpandDiv.hpp`, `TColExpandMax.hpp`, `TColExpandMin.hpp`, `TColExpandExpdif.hpp`, `TExpandS.hpp`
- **Partial / Block-Segment Reductions**:
  `TPartOp.hpp`, `TPartAdd.hpp`, `TPartMul.hpp`, `TPartMax.hpp`, `TPartMin.hpp`, `TPartArgOp.hpp`
- **Type Conversion, Quantization & Layout/Sort**:
  `TCvt.hpp`, `TQuant.hpp`, `TDequant.hpp`, `SetQuantScalar.hpp`, `SetQuantVector.hpp`, `TTrans.hpp`, `TReshape.hpp`, `TConcat.hpp`, `TExtract.hpp`, `TInsert.hpp`, `TTri.hpp`, `TCI.hpp`, `TSort32.hpp`, `TMrgSort.hpp`
- **Synchronization, Cross-Core & Grid/Tile Pipes**:
  `TSync.hpp`, `SyncAll.hpp`, `TPush.hpp`, `TPop.hpp`, `GridTPush.hpp`, `GridTPop.hpp`, `grid_intrinsic.hpp`, `grid_pipe_runtime.hpp`, `common.hpp`, `TPrint.hpp` (plus `custom/` subdirectory)

## 3. `include/pto/common/` Shared Architecture & Pipe Primitives (19 Headers)

- **Architecture, Buffer Limits & Intrinsics**:
  `arch_capability.hpp`, `arch_cce_intrinsic.hpp`, `arch_macro.hpp`, `buffer_limits.hpp`, `constants.hpp`, `type.hpp`, `utils.hpp`
- **Tile, Memory, Fixpipe & Synchronization**:
  `pto_tile.hpp`, `pto_instr.hpp`, `pto_instr_impl.hpp`, `memory.hpp`, `fixpipe.hpp`, `event.hpp`, `fifo.hpp`, `syncall_soft.hpp`, `kernel_meta.hpp`, `tassign_check.hpp`, `cpu_stub.hpp`, `debug.h`

## 4. When to Overlay `pto-isa` Headers

Consider a targeted `pto_isa` header overlay only after inspecting generated `kernels/{aic,aiv}/*.cpp` (in `.benchmark_outputs/latest_ir/`) and confirming the hot loop spends cycles inside a specific `T*` instruction template (e.g., extra pipe barriers in `TSync.hpp`/`fixpipe.hpp`, suboptimal repeat/stride lowering in `TMatmul.hpp`/`TRowSum.hpp`/`TLoad.hpp`, or redundant alignment/mask guards).
