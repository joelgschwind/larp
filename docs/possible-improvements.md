# Possible improvements

Ideas found while overhauling the packages one by one, not yet done. None is a promise: an entry marked **measure first** is a guess until numbers back it, and unmeasured micro-optimisations are declined (see [AGENTS.md](../AGENTS.md)). Remove an entry when it is done or turned down.

## Texture streaming (`larp-hle`, `modules/dstorage`)

| Idea | Today | Expected gain | Before starting |
|---|---|---|---|
| **Reuse buffers** | Every read from a file, and the step between zlib and BCPack, allocates a zero-filled buffer and drops it (`execute`, `unpacked_source`, `read_source`). | Less allocation while streaming, perhaps fewer hitches. | Low risk. The decoded-result store already keeps one buffer per thread, at most 8 MiB; do the same. |
| **Reconsider the decoded-result store's size** | Keeps unpacked textures on disk, up to 256 GB by default (`LARP_DSTORAGE_CACHE_GB`), with up to 256 MiB of RAM waiting to be written. | Disk space and some RAM. | **Measure first:** time of a store hit against unpacking again, on an NVMe drive and a slower one. Unpacking is about 2.5x faster since the overhaul of `larp-formats`, so the store may pay off less. |
| **Avoid reading the destination back** | A newly unpacked texture is copied for the store out of its destination (`Wanted::keep`). | Faster first loads if the destination is memory that is slow to read. | **Measure first:** find out which destinations are write-combined or graphics memory. |

A diagnostics build prints the time per phase (read, inflate, unpack, write, store) every five seconds; `stats.rs` describes the report.

## Texture unpacking (`larp-formats`)

- **AVX2 for BCPack. Measure first.** Needs `unsafe` and a check of the CPU at run time, so it is only worth it if the report above still shows unpacking as the bottleneck.

## Translated shaders (`larp-gpu`, `shader_cache.rs`)

Both need a change to `shader_cache.rs`. Its text is part of the cache key, so any edit has every user's shaders translated again once. Do them together with a change that costs that anyway, such as the overhaul of `larp-shader`.

- **Keep a translation that cannot be saved.** If the cache folder is full or read-only, `cached` returns the write's error and drops the finished translation, so the pipeline that needs the shader is not made. It should use the translation and warn once.
- **One file access less per shader.** A lookup first checks that the file exists and then opens it. Opening it directly saves a file access for every shader found. **Measure first**, on Windows with a virus scanner running.

## Correctness of translated shaders (`larp-shader`)

Found with the reference tests (`crates/larp-shader/tests/reference.rs`). Each changes translations, so each needs its own change, a count of the programs it touches (`larp translate --against`) and a test in the game.

- **Loops end too early.** A translated loop is stopped after 128 rounds in a pixel program, 256 in a vertex or mesh program and 4,096 in a compute program (`count_iteration`), so that missing data cannot hang the graphics card. A genuine longer loop is cut short too. A diagnostics build with `LARP_LOOP_REPORT=1` names the programs it happens to.
- **How a stopped loop leaves.** It leaves by a `ret` from the middle of the program. DXIL does not promise that the other lanes then still meet behind a branch around the loop; if a driver does not let them, operations across lanes see a part of the wave. No driver is known to do so. Leaving to the code behind the loop would not depend on it.
- **Console waves of 64 on cards with waves of 32 (NVIDIA).** Such a wave runs as two halves. Three shortcuts are right for what compilers usually write, and wrong for other programs:
  - Where only some lanes run, or where nothing else in the program needs the halves to exchange, `v_readfirstlane_b32` takes each half's own first lane.
  - A value that could not be translated where it was made counts as zero in the lanes that keep it when a later instruction overwrites it in the others (`kept`). The program is accepted although those lanes may still read it.
  - When no exact form is found, each half works on its own (`with_local_waves`).

  First count the programs of the title that each one touches.
- **Instructions refused:** `s_ff0_i32_b32`, and the overflow that `s_add_i32` and `s_sub_i32` leave in SCC. Only worth adding if a program of the title uses them.

## Thread-local data of the title (`larp-loader`, `tls.rs`)

- **No call per access. Measure first.** The title reaches its thread-local data in 53,246 places, and each now calls a small routine of ours. The instruction it replaces could instead read one of the thread's own TLS slots (`gs:[0x1480 + 8 * slot]`, the same length), which saves a call and a return each time. The slot must then be set on every thread before title code runs there, including threads that existed before the image was mapped; one that is missed crashes. Needs a test in the game.

## Smaller clean-ups

- **`larp-hle`:** `gameinput.rs` has its own table of keyboard stand-in buttons (`FALLBACK_BUTTONS`), next to the one in `larp-core`'s `pad.rs`.
- **`apps/larp`:** `ziplogs.rs` reads `LARP_PIPELINE_CACHE_DIR` without removing quotes, unlike the rest of the program. A quoted path may therefore be missed when logs are collected.

## Documentation and CI

- About 80 of the 235 `LARP_*` names in the code are missing from [environment-variables.md](environment-variables.md), `LARP_DSTORAGE_CACHE_GB` among them. Some are internal or for tests; sort those out first.
- [faq.md](faq.md) calls **Modern PC** the default controls layout; [controls-and-input.md](controls-and-input.md) says **Classic PC**, which is what the code uses.
- CI never builds with the `tracy` feature, so a break there goes unnoticed.

## Waiting for a test in the game

The *Windows Build & Tests* job (`.github/workflows/ci.yml`) builds the program and runs the tests on Windows for every pull request to `main`. It cannot run the game. Still open for the overhauled packages:

- [ ] Start, load a save, travel through a new area (textures), listen for audio faults, open the menus (button icons)
- [ ] With the overhaul of `larp-loader`: mouse camera and map, and the picture over a longer drive (hooks in the title's rendering threads)
- [ ] With the change to loops in shaders of 64 lanes (`fix/shader-loop-exchange`), on an NVIDIA card: lighting, reflections and ray tracing as before, no lost device
