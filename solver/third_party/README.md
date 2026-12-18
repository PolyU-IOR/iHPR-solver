# Third-party dependencies

The LP archive contains the sources it compiles from two dependencies.
The parent [HPR-LP license](../docs/lp/LICENSE) covers its own integration code.

- [PSLP](PSLP/LICENSE) supplies CPU presolve and postsolve under Apache-2.0.
  Its source headers retain their attribution.
- [GPU-Preprocessor](GPU-Preprocessor/LICENSE) supplies GPU presolve and
  folding under the MIT license. See the [author list](GPU-Preprocessor/AUTHORS).

## GPU-Preprocessor

The embedded source is [PolyU-IOR/GPU-Preprocessor at commit `55cdd15a0fcec42a993bc6a29557d7cafcf10765`](https://github.com/PolyU-IOR/GPU-Preprocessor/tree/55cdd15a0fcec42a993bc6a29557d7cafcf10765).
Its LP implementation is in `GPU-Preprocessor/lp`. The license and author
notices are distributed with the dependency.

The integrated Makefile builds the LP source twice, using `GPUPREPROCESSOR_USE_INT64_NNZ`
to select 32-bit or 64-bit sparse offsets. The forced integration header
isolates both dependency namespaces and their CUB/Thrust symbols. Native and
resident adapters dispatch on original nnz. Row and column IDs remain 32-bit.
The upstream standalone build selects one offset width at a time.

Upstream now includes the zero-cost bound policy, async workspace retirement
and reclamation, wide transpose and recovery offsets, mixed-width SpMVOp
descriptors, and chunked wide folding. It also includes Startup row
sparsification, the CSR-only Startup callback, bypassing folding after a
successful Poisson reduction, retiring the redundant Startup working output
after folding, and guarded variable-pair primal correction. The native and
resident device paths still supply HPR-LP's Poisson strategy and row policy.
Resident recovery uses the upstream device postsolve entry, which releases
partially allocated results on exceptions and replays the upstream recovery
tape.

### Local patches

- The embedded LP source includes the standalone checkout's updated CUDA
  kernels for compaction, sparse transpose, doubleton equations, and bound
  strengthening. The native HPR-LP adapter transfers the original device
  arrays at the first Main Apply that builds an independent model and reloads
  the original LP from its host input for postsolve. Large parallel-column
  passes release idle rule workspaces, and bound strengthening allocates
  recovery support rows when the postsolve tape needs them. Deferred
  propagation reads the plan's incoming bounds directly. Bound fixing
  reuses the finalized lower bounds, and singleton-column elimination
  allocates the updated objective only when it removes a column. Apply
  frees each superseded sparse matrix after its last queued use, retaining
  the matrices needed for structural dual recovery through its capture.
- `lp/src/presolve/degenerate_lp.inc.cu` validates exceptional presolve exits
  and solves zero-nnz LPs using constant rows and independent bounds.
  `lp/src/folding/folding.cu` supplies an identity recovery record for
  originally zero-nnz inputs. The HPR-LP adapters retain valid committed
  models on unconfirmed direction flags and certify recovered terminal
  solutions against the original LP. The integrated tests exercise terminal
  status and primal recovery for each offset width.

See [the presolve and recovery overview](../../ALGORITHMS.md#3-lp-transformations-and-recovery) for the handoff.
The source snapshot excludes standalone programs, sample models,
download scripts and distributed dependencies.
