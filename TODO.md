# What still needs to be done

This is an early fan build. **You are welcome to fix any of these** – fork the repository and open a pull request.
Please never add game files, keys or anything else taken from the game.

The renderer source is in [`renderer/`](renderer/) (build instructions in `renderer/README.md`). Its `verify_source.py`
checks the unmodified Saros-Recomp tree, so it reports the files changed here.

## Performance

- [ ] **Processor limit in heavy areas.** Without frame generation the frame rate drops from 60 to about 40 in big,
  dense areas while the graphics card is only about 75 % busy, so lower resolution or settings hardly help.
  Look at the command processing (`renderer/source/core/kyty/graphics/guest_gpu/graphicsRun.cpp`) and the GPU
  read-backs (`.../host_gpu/renderer/cache/bufferCache.cpp`; the `[kyty-readback]` lines in `last-game.log` show the
  waiting time).
- [ ] **Short stops on the first visit to an area** (0.2–1.2 s measured). Compute shaders that write images are
  compiled while the game waits: `[kyty-gpl] stall … compute-sync … why=writes-images` in the log,
  `.../renderer/pipeline/pipelineCache.cpp` and `pipelinePrecompile.cpp`.
- [ ] **Video memory on 12 GB cards.** At 100 % render resolution the memory runs full and the game stutters
  (`.../renderer/cache/textureCache.cpp`; set `KYTY_TEXTURE_GC_LOG=1` for `[texture-gc]` lines). The default is 67 %.

## Picture

- [ ] **Black vertical bars** for single frames, now and then while new shaders load. Suspected: asynchronous compute
  shaders are left out while their pipeline compiles (`.../renderer/renderCompute.cpp`, `[async-compute] … left out
  while …` in the log). Not proven.

## Testing

- [ ] Only the first area was measured. Other areas, bosses, cutscenes, other graphics cards and cards with 8 GB are
  untested.

## Reporting a problem

Use the **Help** page of the launcher to create a report, then open an [issue](../../issues).
