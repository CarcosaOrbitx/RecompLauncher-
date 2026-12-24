# SAROS Launcher

**Unofficial fan project.** Not affiliated with Sony Interactive Entertainment or Housemarque.
It contains **no game files** – you need your own legally obtained copy of the game.

🇩🇪 [Deutsch weiter unten](#deutsch)

## Download

Latest version under **[Releases](../../releases/latest)**: `SAROS-Launcher-2.10.0.zip`.

## What you need

| | |
|---|---|
| **The game** | your own copy of SAROS as a decrypted dump of **PPSA07631**, version `01.005.002` (the kit also takes `01.000.000`) |
| **The PC kit** | [Saros PC Kit for Windows](https://github.com/portingpete/Saros-Recomp/releases) from *portingpete/Saros-Recomp* – built on [AnyPS5](https://github.com/boykopovar/AnyPS5), it turns your game files into a Windows game |
| **This launcher** | from [Releases](../../releases/latest) – it installs the repaired renderer for you |
| **.NET** | [.NET 9 Desktop Runtime (x64)](https://dotnet.microsoft.com/download/dotnet/9.0) |
| **PC** | Windows 10/11, graphics card with Vulkan 1.3, 12 GB video memory recommended (tested on RTX 5070 · Ryzen 7 7800X3D), 120 Hz monitor for 120 FPS |

This project does not provide the game, keys, or any way to get or decrypt it.

## What you still have to do yourself

1. Get your own dump of the game and set up the PC kit with it (open its **Play Saros.exe** once, as the kit describes).
2. Install the .NET 9 Desktop Runtime.
3. Unzip the launcher anywhere (not into `Program Files`) and start `SAROS Launcher.exe`.
4. Under **Folders & updates** choose your `Saros Windows` folder (the one with `play\Saros.exe`).
5. Press **Play**. The first start compiles shaders and takes longer – only once.

## How smooth is it?

Measured at 2560 × 1440 on an RTX 5070 and Ryzen 7 7800X3D, one area of the game:

- **120 FPS with FSR** (recommended): about 90–115 frames shown.
- **60 FPS** (no frame generation): 60 in calm areas, down to about 40 in big, dense areas. There the processor is the limit,
  so a lower resolution or lower settings do not help much.

F10 in the game switches between the two. F6 shows the FPS display.

## Still open – help wanted

Details and where to look in the code: **[TODO.md](TODO.md)**.

- The processor limit in big fights and dense areas (renderer command processing and GPU read-backs).
- A short stop (up to about a second) on the first visit to an area, while a new shader is compiled.
- Rarely, black vertical bars for a single moment.
- Ground flicker while walking, wobbling cutscenes, rare crashes or hangs (mostly when cutscenes start),
  and DLSS5 (experimental) is very heavy.
- Only parts of the game are tested. Please report problems with a report from the launcher (**Help** page) under
  [Issues](../../issues).

## Automatic updates

Launcher and renderer **update themselves at every start, without asking**, from the releases of this repository.
Every file is checked against the SHA-256 list of the release before it is installed; the previous versions are kept
(`SAROS Launcher.alt.exe`, `Updates\launcher\sicherung`). Without internet the launcher simply starts.
The launcher's **GitHub** page shows what is new.

## Source code and licences

The renderer (`kyty_gpu.prx`) is built on [Kyty](https://github.com/InoriRus/Kyty) / [AnyPS5](https://github.com/boykopovar/AnyPS5)
and the renderer of the Saros-Recomp project, and is distributed under the **GPL version 2**. Its complete source code is attached
to every release (`SAROS-Renderer-source-*.zip`), with the original notices and licences.
The launcher is provided free of charge as part of this fan project.

---

## Deutsch

**Inoffizielles Fanprojekt**, keine Verbindung zu Sony Interactive Entertainment oder Housemarque.
**Keine Spieldateien** enthalten – du brauchst deine eigene, legal erworbene Kopie des Spiels.

**Download:** unter [Releases](../../releases/latest) `SAROS-Launcher-2.10.0.zip`.

**Du brauchst:**

| | |
|---|---|
| **Das Spiel** | deine eigene Kopie von SAROS als entschlüsselten Dump von **PPSA07631**, Version `01.005.002` (das Kit nimmt auch `01.000.000`) |
| **Das PC-Kit** | [Saros PC Kit für Windows](https://github.com/portingpete/Saros-Recomp/releases) von *portingpete/Saros-Recomp* – baut auf [AnyPS5](https://github.com/boykopovar/AnyPS5) auf und macht aus deinen Spieldateien ein Windows-Spiel |
| **Diesen Launcher** | unter [Releases](../../releases/latest) – er installiert den reparierten Renderer selbst |
| **.NET** | [.NET 9 Desktop Runtime (x64)](https://dotnet.microsoft.com/download/dotnet/9.0) |
| **PC** | Windows 10/11, Grafikkarte mit Vulkan 1.3, 12 GB Grafikspeicher empfohlen (getestet: RTX 5070 · Ryzen 7 7800X3D), für 120 FPS ein 120-Hz-Bildschirm |

Das Projekt liefert weder das Spiel noch Schlüssel oder einen Weg, es zu bekommen oder zu entschlüsseln.

**Das musst du selbst noch tun:**

1. Deinen eigenen Dump des Spiels besorgen und das PC-Kit damit einrichten (einmal dessen **Play Saros.exe** öffnen).
2. Die .NET-9-Desktop-Runtime installieren.
3. Das Launcher-ZIP irgendwo entpacken (nicht nach `Program Files`) und `SAROS Launcher.exe` starten.
4. Unter **Ordner & Updates** den Ordner `Saros Windows` wählen (darin liegt `play\Saros.exe`).
5. **Spielen**. Der erste Start übersetzt Shader und dauert länger – nur dieses eine Mal.

**Wie flüssig ist es?** Gemessen bei 2560 × 1440 auf RTX 5070 und Ryzen 7 7800X3D, in einem Gebiet des Spiels:

- **120 FPS mit FSR** (empfohlen): etwa 90–115 angezeigte Bilder.
- **60 FPS** (ohne Bildgenerierung): 60 in ruhigen Gebieten, in großen, dichten Gebieten bis etwa 40. Dort bremst der
  Prozessor, deshalb helfen weniger Auflösung oder niedrigere Einstellungen wenig.

F10 im Spiel schaltet zwischen beiden um, F6 zeigt die FPS-Anzeige.

**Noch offen – Hilfe willkommen:** die Prozessorgrenze in großen Kämpfen; ein kurzer Stopp (bis etwa eine Sekunde) beim
ersten Besuch eines Gebiets; selten kurz schwarze senkrechte Balken; Bodenflackern, wackelnde Zwischensequenzen, seltene Abstürze oder Hänger; getestet sind erst Teile des Spiels. Fehler bitte mit
einem Bericht aus dem Launcher (Seite **Hilfe**) unter [Issues](../../issues) melden. Die ganze Liste auf Deutsch und Englisch steht in [TODO.md](TODO.md).

**Automatische Updates:** Launcher und Renderer aktualisieren sich **bei jedem Start selbst, ohne zu fragen**, aus den
Releases dieses Repos. Jede Datei wird vorher mit der SHA-256-Liste geprüft, die alte Version bleibt als Sicherung.
Ohne Internet startet der Launcher ganz normal. Die Seite **GitHub** im Launcher zeigt, was neu ist.

**Quellcode:** Der Renderer steht unter der **GPL v2**; der vollständige Quellcode liegt bei jedem Release.
