# SM 10.7 optimization with Codex

Codex ran `gpt-6.2-astra` with `model_reasoning_effort="medium"` on four
Rubin GPUs. The run started from upstream `main` at `aebc6d1` and used the
isolated benchmark suite from the `benchmarks` branch at `0d7d829`.

## Original prompt

```text
Optimize https://github.com/meta-pytorch/dist_moe with new SM 10.7 tcgen05 instructions on this 4xGPU Rubin node. The time limit for this task is 7.5 hours (hard deadline 2026-12-13 13:30:17 UTC). Use https://github.com/meta-pytorch/dist_moe/tree/benchmarks/benchmarks/isolated to evaluate your work.

Engineering methodology

Approach this task as a GPU performance research engineer. Develop a first-principles understanding of the existing implementation and the underlying hardware architecture.

- Construct a mental model of the hardware using architectural documentation, existing kernels, microbenchmarks, and profiling.
- Identify the architectural constraints that motivated the existing implementation. Determine which constraints have changed with the new hardware generation.
- Derive optimization opportunities from this analysis. Consider whether previous design decisions remain appropriate.
- Maintain a list of optimization hypotheses, their dependencies, supporting evidence, and experimental outcomes.
- Recognize that individual changes may be performance-neutral or detrimental in isolation while enabling subsequent optimizations. Evaluate related changes collectively.
- When an optimization fails, distinguish between an incorrect hypothesis, an implementation defect, and an unresolved dependency.
- Periodically revisit your architectural model and unexplored hypotheses as experimental evidence accumulates.
- Exercise engineering judgment regarding performance improvements, workload relevance, correctness, maintainability, and implementation complexity.

Use the available time productively. Before concluding, critically evaluate whether additional experimentation is likely to yield meaningful improvements. Justify your stopping decision.

Upon completion of the task, write a three-paragraph summary with a 500-word limit. The first paragraph explains what you achieved performance-wise. The second and third paragraphs describe successful and notable failed optimizations, respectively.

Work in /home/me/dist_moe. Use only this fresh upstream source, /benchmark-upstream (read-only), installed toolchains, public architecture documentation and your experiments. Avoid earlier attempts, forks, private clones and previous results. Never read or print credentials or environment dumps. Adapt the upstream isolated benchmark only as needed for EP4 Rubin and provider provenance, preserving timing, numerical checks and graph verification. Use identical workloads and settings for baseline and candidate. Save the harness adaptation, experiment commands, source diffs including new files, timing samples, checks, instruction evidence and profiler artifacts in /work. Provide concise visible experiment updates and save the three paragraphs to /work/SUMMARY.md. Keep the checkout and container available. No pushes.
```

## Evaluation environment

The SM107 BF16 and block-scaled paths were evaluated on four Rubin GPUs with Python
3.14, PyTorch 2.16 development builds, CUDA 13.5, CUTLASS DSL 4.9 and NCCL
2.32.7. The [MXFP8 kernel guide](docs/mxfp8_kernel_design.md) describes
the instruction and tile selection. This PyTorch build requires pre-existing
lazy copy-on-write inputs to be materialized before CUDA graph capture.
