<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../media/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../media/logo-light.svg">
    <img alt="4gbVramStrata" src="../media/logo-dark.svg" width="520">
  </picture>

  <p>Führe große Mixture-of-Experts-Sprachmodelle mit 24B–40B+ lokal auf einem Laptop mit 4 GB VRAM aus (Windows und Linux, CUDA 13) – mit adaptivem PCIe-Expert-Caching, verlustfreien KV-Optionen und einer Weboberfläche mit Live-Telemetrie.</p>

  <p><a href="../../README.md">English</a> · <a href="README.ru.md">Русский</a> · <a href="README.es.md">Español</a> · <strong>Deutsch</strong> · <a href="README.fr.md">Français</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a></p>

  <p><strong>v0.1.68</strong> · CUDA 13 (<code>sm_75</code>–<code>sm_120</code>) · Windows und Linux · <a href="../../LICENSE">MIT-Lizenz</a></p>
  <p><a href="#schnellstart">Schnellstart</a> · <a href="#modelle-und-geschwindigkeit">Modelle und Geschwindigkeit</a> · <a href="#dokumentation">Dokumentation</a> · <a href="#unterstützung">Unterstützung</a></p>
</div>

## Live-Demos

<div align="center">
  <img src="../media/demo-chat-16x9.gif" alt="Live-Basalt-Chatoberfläche von 4gbVramStrata mit Gemma 4 26B-A4B und 4 GB VRAM" width="820">
  <p>Gemma 4 26B-A4B QAT-UD-Q4_K_XL streamt Antworten lokal auf einem RTX 3050 Laptop mit 4 GB.</p>
  <img src="../media/demo-monitor-16x9.gif" alt="Live-Monitor-Dashboard von 4gbVramStrata mit Decode/Prefill-Diagrammen und Expert-Cache-Heatmap" width="820">
  <p>Echtzeit-Sparklines für Decode/Prefill, VRAM-/RAM-Anzeigen und eine hexagonale Expert-Cache-Karte.</p>
</div>

## Schnellstart

> **Du nutzt zum ersten Mal lokale Modelle?** Beginne mit der [Schnellstartanleitung für Einsteiger](../QUICKSTART.md) – Programmierkenntnisse sind nicht erforderlich.

| Windows | Linux |
| --- | --- |
| Lade die neueste ZIP-Datei herunter → entpacke sie → doppelklicke auf `START-HERE.bat` → öffne [127.0.0.1:8080](http://127.0.0.1:8080/) | Führe `./setup.sh` aus → wähle ein Modell → starte `./run-<model>.sh` → öffne [127.0.0.1:8080](http://127.0.0.1:8080/) |

## Warum 4gbVramStrata?

- **MoE-Ausführung mit 4 GB VRAM:** adaptive PCIe-Fehleraufteilung, Doorbell-Überlappung, topologiebewusster CPU-Pool, AVX2-Kernel für mehrere Tokens, CPU-seitige Aktivierungs-Vorquantisierung und `sm_86`-Belegungsoptimierung.
- **Live-Basalt-Weboberfläche und OpenAI-API:** Chat mit zuschaltbarem Denkmodus, Sampling-Einstellungen pro Chat, Anhängen und MCP-Tools; Monitor-Telemetrie für `Decode`, `Prefill`, `Experts` und `Logs`; Umschalter zur klassischen Oberfläche; `/v1/chat/completions`.
- **Qualität und Genauigkeit zuerst:** verlustfreie KV-Standardeinstellungen – `FP16` für Gemma 4 und `FP8` für Inkling 2 Mini – geprüft mit dem 22-Prompt-[Qualitätstest](../QUALITY-4GB.md).
- **Ein gemeinsamer Quellbaum für Windows und Linux:** native C++/CUDA-Engine (`_WIN32` und Linux), synchronisiert zwischen [`RandoTeam/4gbVramStrata`](https://github.com/RandoTeam/4gbVramStrata) (Windows) und [`RandoTeam/4gbVramStrata-Linux`](https://github.com/RandoTeam/4gbVramStrata-Linux) (Linux).

## Modelle und Geschwindigkeit

Unterstützt werden 14 Modellfamilien, gruppiert nach dem vorgesehenen Hardwarepfad. Quantisierungsgrößen, Speicherbedarf und Kompatibilitätsdetails findest du im [vollständigen Modellhandbuch](../MODELS-4GB.md).

**Alltagsmodelle für Laptops mit 4–6 GB**

Gemma 4 26B-A4B · Clover-35B-A3B · Inkling 2 Mini · Flint 40B-A2.5B · LFM2.5-24B-A2B · Qwen3.6-35B-A3B · Ornith 1.5-35B-A3B · Tiel Coder 35B-A3B · MiniCPM-V 4.7 35B-A3B

**Für Systeme mit mindestens 32 GB RAM, Workstations oder eine separate Engine**

Qwen4-35B-A3B (`q4_lite` / `qwen4exp`) · Kolibri 1 (78B) · GLM 5.3 Flash (320B) · DeepSeek V4 Flash (284B) · Qwen3.8-Flash-Next (`flash_next`)

### Ungefähre Referenzwerte

RTX 3050 Laptop 4 GB · Ryzen 5 5500U · 30 GB RAM. Die Geschwindigkeit hängt stark vom Leistungslimit des Laptops ab: Automatisierte Läufe mit etwa 40 W GPU-Leistung und CPU-Governor `powersave` sind nicht mit Läufen bei voller Leistung vergleichbar. HTTP-Chat und Engine-Decodierung sind unterschiedliche Arbeitslasten; Windows wurde seit `v0.1.45-poly.10` nicht erneut gemessen.

| Modell | Referenzstatus | Ungefähres Ergebnis |
| --- | --- | --- |
| Gemma 4 26B-A4B QAT-UD-Q4_K_XL (14.7 GB) | **Derzeit installiert (aktive Referenz)** | `31.3 tok/s` HTTP-Chat, Linux (`v0.1.66` eingefroren) · mittlere Engine-Decodierung `37.13 tok/s` (`all9_geom 34.57`, Wave 2C-bis, 7. Dez., 40 W / `powersave`) · Prefill `471–735 tok/s` · Qualitätstest `21/22` |
| Qwen4-35B-A3B UD-Q3_K_XL | **Installiert — separate Engine** | Schätzung: 30.9 GB RAM / 2.4–3.5 GB VRAM. Pfad `q4_lite` / `qwen4exp`: [Qwen4-Handbuch](../QWEN4-4GB.md) |
| Clover-35B-A3B-Preview APEX-I-NANOPLUS (12.6 GB) | **Historische Referenz** (`v0.1.66`) | Linux `39.2 tok/s` · Windows-Verlauf `38.1 tok/s` · Prompt-Einlesen `542 tok/s` · Qualitätstest `22/22` |
| Inkling 2 Mini UD-Q4_K_XL (17 GB) | **Historische Referenz** (`v0.1.66`) | Linux `24.1 tok/s` · Prompt-Einlesen `214 tok/s` |
| Flint 40B-A2.5B UD-Q3_K_XL (17.2 GB) | **Historische Referenz** (Windows) | Windows-Verlauf `21.9 tok/s` · Prompt-Einlesen `331 tok/s` · Qualitätstest `21/22` |

Vollständige, nach Leistungslimit gekennzeichnete Messungen und Qualitätsergebnisse: [BENCH-4GB.md](../BENCH-4GB.md) · [QUALITY-4GB.md](../QUALITY-4GB.md).

## Dokumentation

| Anleitung | Inhalt |
| --- | --- |
| [Schnellstart für Einsteiger](../QUICKSTART.md) | Windows-Installation aus einer ZIP-Datei und Linux-Einrichtung, Schritt für Schritt |
| [Modelle](../MODELS-4GB.md) | Unterstützte Familien, Quantisierungen und Kompatibilität |
| [Benchmarks](../BENCH-4GB.md) | Gemessene Leistung, Einstellungen und Leistungslimits |
| [Qualitätstest](../QUALITY-4GB.md) | Qualitätstest mit 22 Prompts und Ergebnisse |
| [Qwen4 mit 4 GB](../QWEN4-4GB.md) | Separater Engine-Pfad `q4_lite` |
| [Plattformen](../PLATFORMS.md) | Was kompiliert, läuft und ausgeliefert wird |
| [Entwicklung](../DEVELOPMENT.md) | Repository-Ablauf und Verifizierung |
| [Release](../RELEASE.md) | Release-Vertrag und Paketierung |
| [Testmethodik](../TESTING-METHODOLOGY.md) | Regeln für Benchmarks, Qualität und Nachweise |
| [Dokumentationsindex](../INDEX.md) | Vollständige Übersicht der Projektdokumentation |

## Unterstützung

<div align="center">
  <p>Auf einem einzigen RTX-3050-Laptop mit 4 GB entwickelt, abgestimmt und getestet – wenn du damit lokale MoE-Modelle auf deinem Rechner nutzen konntest, spendiere dem Autor gern einen Kaffee:</p>
  <p>
    <a href="https://www.tbank.ru/cf/9YuuZydrQlI"><img src="../media/donate-tbank.svg" alt="Mit T-Bank spenden"></a>
    <a href="../../DONATION.md#direct-banking-russia-cis-and-central-asia"><img src="../media/donate-kaspi.svg" alt="Mit Kaspi spenden"></a>
    <a href="../../DONATION.md#worldwide-support-direct-cryptocurrency"><img src="../media/donate-crypto.svg" alt="Mit Kryptowährung spenden"></a>
  </p>
  <p><a href="../../DONATION.md">Spendeninformationen und weitere Unterstützungsmöglichkeiten</a></p>
</div>

## Mitwirkende und Lizenz

Basiert auf [Strata](https://github.com/Niko1221/Strata), [PolyStrata](https://github.com/VecSzn/PolyStrata) und [Basalt](https://github.com/jesdga95/basalt). Lizenziert unter der [MIT-Lizenz](../../LICENSE).
