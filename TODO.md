# What still needs to be fixed · Was noch behoben werden muss

🇬🇧 English first · 🇩🇪 [Deutsch weiter unten](#deutsch)

This is an early fan build. **You are welcome to fix any of these** – fork the repository and open a pull request.
Please never add game files, keys or anything else taken from the game.

The renderer source is in [`renderer/`](renderer/) (build instructions in `renderer/README.md`). Its `verify_source.py`
checks the unmodified Saros-Recomp tree, so it reports the files changed here. Paths below start at
`renderer/source/core/kyty/graphics/`. The game log is `last-game.log` in your `Saros Windows` folder.

## Performance

- [ ] **Processor limit in heavy areas.** Without frame generation the frame rate drops from 60 to about 40 in big,
  dense areas while the graphics card is only about 75 % busy, so lower resolution or settings hardly help.
  Look at the command processing (`guest_gpu/graphicsRun.cpp`) and the GPU read-backs
  (`host_gpu/renderer/cache/bufferCache.cpp`; the `[kyty-readback]` lines in the log show the waiting time).
- [ ] **Short stops on the first visit to an area** (0.2–1.2 s measured). Compute shaders that write images are compiled
  while the game waits: `[kyty-gpl] stall … compute-sync … why=writes-images` in the log,
  `host_gpu/renderer/pipeline/pipelineCache.cpp` and `pipelinePrecompile.cpp`.
- [ ] **Video memory on 12 GB cards.** At 100 % render resolution the memory runs full and the game stutters
  (`host_gpu/renderer/cache/textureCache.cpp`; set `KYTY_TEXTURE_GC_LOG=1` for `[texture-gc]` lines). The default is 67 %.
- [ ] **DLSS5 (experimental) is very heavy** and can stutter badly (`presentation/neuralPass.cpp`,
  `host_gpu/renderer/upscaler/dlss.cpp`).

## Picture

- [ ] **Black vertical bars** for single frames, now and then while new shaders load. Suspected: asynchronous compute
  shaders are left out while their pipeline compiles (`host_gpu/renderer/renderCompute.cpp`,
  `[async-compute] … left out while …` in the log). Not proven.
- [ ] **Ground flickers** for single frames while walking. Cause unknown. *(reported earlier)*
- [ ] **Hair looks grainy** at reduced render resolution.
- [ ] **Cutscenes can wobble**, and there are single picture errors. *(reported earlier)*

## Stability

- [ ] **Rare crashes and hangs**, mainly when cutscenes start. *(reported earlier, not re-checked with 2.10.0)*
- [ ] A rare crash while loading (`unknown op`) is now caught, but its cause is not known (`guest_gpu/graphicsRun.cpp`).

## Testing

- [ ] Only the first area was measured. Other areas, bosses, cutscenes, other graphics cards and cards with 8 GB are
  untested.

## Reporting a problem

Use the **Help** page of the launcher to create a report, then open an [issue](../../issues).

---

## Deutsch

Das ist ein früher Fan-Stand. **Ihr dürft jeden dieser Punkte gern selbst beheben** – das Repo forken und einen
Pull-Request öffnen. Bitte nie Spieldateien, Schlüssel oder anderes aus dem Spiel hochladen.

Der Quelltext des Renderers liegt in [`renderer/`](renderer/) (Bauanleitung in `renderer/README.md`). Dessen
`verify_source.py` prüft den unveränderten Saros-Recomp-Stand und meldet deshalb die hier geänderten Dateien. Die Pfade
unten beginnen bei `renderer/source/core/kyty/graphics/`. Das Spielprotokoll ist `last-game.log` im Ordner `Saros Windows`.

### Leistung

- [ ] **Der Prozessor bremst in großen Gebieten.** Ohne Bildgenerierung fällt die Bildrate in großen, dichten Gebieten
  von 60 auf etwa 40, während die Grafikkarte nur zu etwa 75 % ausgelastet ist. Weniger Auflösung oder niedrigere
  Einstellungen helfen deshalb kaum. Ansatzpunkte: Befehlsverarbeitung (`guest_gpu/graphicsRun.cpp`) und das
  Zurücklesen von der Grafikkarte (`host_gpu/renderer/cache/bufferCache.cpp`, Zeilen `[kyty-readback]` im Protokoll).
- [ ] **Kurze Stopps beim ersten Besuch eines Gebiets** (0,2–1,2 s gemessen). Rechen-Shader, die Bilder schreiben, werden
  übersetzt, während das Spiel wartet: `[kyty-gpl] stall … compute-sync … why=writes-images` im Protokoll,
  `host_gpu/renderer/pipeline/pipelineCache.cpp` und `pipelinePrecompile.cpp`.
- [ ] **Grafikspeicher auf 12-GB-Karten.** Bei 100 % Render-Auflösung läuft der Speicher voll und das Spiel ruckelt
  (`host_gpu/renderer/cache/textureCache.cpp`, mit `KYTY_TEXTURE_GC_LOG=1`). Standard ist 67 %.
- [ ] **DLSS5 (experimentell) ist sehr schwer** und kann stark ruckeln (`presentation/neuralPass.cpp`,
  `host_gpu/renderer/upscaler/dlss.cpp`).

### Bild

- [ ] **Schwarze senkrechte Balken** für einzelne Bilder, gelegentlich während neue Shader laden. Vermutung: asynchrone
  Rechen-Shader werden ausgelassen, solange ihre Pipeline übersetzt wird (`host_gpu/renderer/renderCompute.cpp`,
  `[async-compute] … left out while …`). Nicht bewiesen.
- [ ] **Der Boden flackert** beim Laufen für einzelne Bilder. Ursache unbekannt. *(früher gemeldet)*
- [ ] **Haare wirken griesig** bei verringerter Render-Auflösung.
- [ ] **Zwischensequenzen können wackeln**, dazu einzelne Bildfehler. *(früher gemeldet)*

### Stabilität

- [ ] **Seltene Abstürze und Hänger**, vor allem beim Start von Zwischensequenzen. *(früher gemeldet, mit 2.10.0 nicht
  erneut geprüft)*
- [ ] Ein seltener Absturz beim Laden (`unknown op`) wird jetzt abgefangen, die Ursache ist aber unbekannt
  (`guest_gpu/graphicsRun.cpp`).

### Testen

- [ ] Gemessen ist nur das erste Gebiet. Andere Gebiete, Bosse, Zwischensequenzen, andere Grafikkarten und Karten mit
  8 GB sind ungetestet.

### Fehler melden

Auf der Seite **Hilfe** im Launcher einen Bericht erstellen und dann ein [Issue](../../issues) öffnen.
