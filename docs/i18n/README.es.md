<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../media/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../media/logo-light.svg">
    <img alt="4gbVramStrata" src="../media/logo-dark.svg" width="520">
  </picture>

  <p>Ejecuta localmente grandes modelos de lenguaje Mixture-of-Experts de 24B–40B+ en un portátil con 4 GB de VRAM (Windows y Linux, CUDA 13), con caché adaptativa de expertos por PCIe, opciones de KV sin pérdida y una interfaz web con telemetría en tiempo real.</p>

  <p><a href="../../README.md">English</a> · <a href="README.ru.md">Русский</a> · <strong>Español</strong> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a></p>

  <p><strong>v0.1.68</strong> · CUDA 13 (<code>sm_75</code>–<code>sm_120</code>) · Windows y Linux · <a href="../../LICENSE">Licencia MIT</a></p>
  <p><a href="#inicio-rápido">Inicio rápido</a> · <a href="#modelos-y-velocidad">Modelos y velocidad</a> · <a href="#documentación">Documentación</a> · <a href="#asistencia">Asistencia</a></p>
</div>

## Demostraciones en directo

<div align="center">
  <img src="../media/demo-chat-16x9.gif" alt="Interfaz Basalt Chat en directo de 4gbVramStrata ejecutando Gemma 4 26B-A4B con 4 GB de VRAM" width="820">
  <p>Gemma 4 26B-A4B QAT-UD-Q4_K_XL genera respuestas en streaming localmente en una RTX 3050 Laptop 4 GB.</p>
  <img src="../media/demo-monitor-16x9.gif" alt="Panel Monitor en directo de 4gbVramStrata con gráficos Decode/Prefill y mapa de calor de la caché de expertos" width="820">
  <p>Gráficos en tiempo real de Decode/Prefill, VRAM/RAM y un mapa hexagonal de la caché de expertos.</p>
</div>

## Inicio rápido

> **¿Es tu primera vez con modelos locales?** Empieza con la [guía de inicio rápido para principiantes](../QUICKSTART.md); no necesitas programar.

| Windows | Linux |
| --- | --- |
| Descarga el ZIP más reciente → descomprímelo → haz doble clic en `START-HERE.bat` → abre [127.0.0.1:8080](http://127.0.0.1:8080/) | Ejecuta `./setup.sh` → elige un modelo → ejecuta `./run-<model>.sh` → abre [127.0.0.1:8080](http://127.0.0.1:8080/) |

## Por qué 4gbVramStrata

- **Ejecución de MoE con 4 GB de VRAM:** división adaptativa de fallos de caché PCIe, solapamiento doorbell, grupo de CPU consciente de la topología, kernels AVX2 de varios tokens, pre-cuantización de activaciones en CPU y ajuste de ocupación para `sm_86`.
- **Interfaz web Basalt en directo + API de OpenAI:** chat con opción para activar el razonamiento, muestreo por conversación, archivos adjuntos y herramientas MCP; telemetría Monitor para `Decode`, `Prefill`, `Experts` y `Logs`; opción para cambiar a la interfaz clásica; `/v1/chat/completions`.
- **La calidad y precisión son prioritarias:** valores predeterminados de KV sin pérdida —`FP16` en Gemma 4 y `FP8` en Inkling 2 Mini—, comprobados con la [prueba de calidad](../QUALITY-4GB.md) de 22 prompts.
- **Un único árbol compartido para Windows y Linux:** motor nativo C++/CUDA (`_WIN32` y Linux), sincronizado entre [`RandoTeam/4gbVramStrata`](https://github.com/RandoTeam/4gbVramStrata) (Windows) y [`RandoTeam/4gbVramStrata-Linux`](https://github.com/RandoTeam/4gbVramStrata-Linux) (Linux).

## Modelos y velocidad

Admite 14 familias de modelos, agrupadas según la ruta de hardware prevista. Consulta la [guía completa de modelos](../MODELS-4GB.md) para ver tamaños de cuantización, estimaciones de memoria y detalles de compatibilidad.

**Modelos recomendados para portátiles de 4–6 GB**

Gemma 4 26B-A4B · Clover-35B-A3B · Inkling 2 Mini · Flint 40B-A2.5B · LFM2.5-24B-A2B · Qwen3.6-35B-A3B · Ornith 1.5-35B-A3B · Tiel Coder 35B-A3B · MiniCPM-V 4.7 35B-A3B

**Para equipos con 32 GB o más de RAM, estaciones de trabajo o un motor independiente**

Qwen4-35B-A3B (`q4_lite` / `qwen4exp`) · Kolibri 1 (78B) · GLM 5.3 Flash (320B) · DeepSeek V4 Flash (284B) · Qwen3.8-Flash-Next (`flash_next`)

### Resultados de referencia aproximados

RTX 3050 Laptop 4 GB · Ryzen 5 5500U · 30 GB de RAM. La velocidad depende mucho del perfil de energía del portátil: las ejecuciones automatizadas, cerca de 40 W para la GPU y con la CPU en `powersave`, no son comparables con las realizadas a plena potencia. El chat HTTP y la decodificación del motor son cargas distintas; Windows no se ha vuelto a medir desde `v0.1.45-poly.10`.

| Modelo | Estado de referencia | Resultado aproximado |
| --- | --- | --- |
| Gemma 4 26B-A4B QAT-UD-Q4_K_XL (14.7 GB) | **Instalado actualmente (referencia activa)** | Chat HTTP de `31.3 tok/s`, Linux (`v0.1.66` congelado) · media de decodificación del motor de `37.13 tok/s` (`all9_geom 34.57`, Wave 2C-bis, 7 dic., 40 W / `powersave`) · Prefill `471–735 tok/s` · prueba de calidad `21/22` |
| Qwen4-35B-A3B UD-Q3_K_XL | **Instalado — motor independiente** | Estimación: 30.9 GB de RAM / 2.4–3.5 GB de VRAM. Ruta `q4_lite` / `qwen4exp`: [guía de Qwen4](../QWEN4-4GB.md) |
| Clover-35B-A3B-Preview APEX-I-NANOPLUS (12.6 GB) | **Referencia histórica** (`v0.1.66`) | Linux `39.2 tok/s` · histórico de Windows `38.1 tok/s` · lectura del prompt `542 tok/s` · prueba de calidad `22/22` |
| Inkling 2 Mini UD-Q4_K_XL (17 GB) | **Referencia histórica** (`v0.1.66`) | Linux `24.1 tok/s` · lectura del prompt `214 tok/s` |
| Flint 40B-A2.5B UD-Q3_K_XL (17.2 GB) | **Referencia histórica** (Windows) | Histórico de Windows `21.9 tok/s` · lectura del prompt `331 tok/s` · prueba de calidad `21/22` |

Mediciones completas etiquetadas por perfil de energía y resultados de calidad: [BENCH-4GB.md](../BENCH-4GB.md) · [QUALITY-4GB.md](../QUALITY-4GB.md).

## Documentación

| Guía | Contenido |
| --- | --- |
| [Inicio rápido para principiantes](../QUICKSTART.md) | Instalación desde ZIP en Windows y configuración de Linux, paso a paso |
| [Modelos](../MODELS-4GB.md) | Familias admitidas, cuantizaciones y compatibilidad |
| [Benchmarks](../BENCH-4GB.md) | Rendimiento medido, ajustes y perfiles de energía |
| [Prueba de calidad](../QUALITY-4GB.md) | Comprobación de calidad de 22 prompts y resultados |
| [Qwen4 con 4 GB](../QWEN4-4GB.md) | Ruta del motor independiente `q4_lite` |
| [Plataformas](../PLATFORMS.md) | Qué se compila, se ejecuta y se distribuye |
| [Desarrollo](../DEVELOPMENT.md) | Flujo de trabajo del repositorio y verificación |
| [Publicación](../RELEASE.md) | Requisitos de publicación y empaquetado |
| [Metodología de pruebas](../TESTING-METHODOLOGY.md) | Reglas de benchmarks, calidad y evidencias |
| [Índice de documentación](../INDEX.md) | Mapa completo de la documentación del proyecto |

## Asistencia

<div align="center">
  <p>Creado, ajustado y evaluado en un único portátil RTX 3050 con 4 GB. Si te ha permitido ejecutar modelos MoE locales en tu equipo, considera invitar al autor a un café:</p>
  <p>
    <a href="https://www.tbank.ru/cf/9YuuZydrQlI"><img src="../media/donate-tbank.svg" alt="Donar con T-Bank"></a>
    <a href="../../DONATION.md#direct-banking-russia-cis-and-central-asia"><img src="../media/donate-kaspi.svg" alt="Donar con Kaspi"></a>
    <a href="../../DONATION.md#worldwide-support-direct-cryptocurrency"><img src="../media/donate-crypto.svg" alt="Donar con criptomonedas"></a>
  </p>
  <p><a href="../../DONATION.md">Detalles de donaciones y otras formas de colaborar</a></p>
</div>

## Créditos y licencia

Basado en [Strata](https://github.com/Niko1221/Strata), [PolyStrata](https://github.com/VecSzn/PolyStrata) y [Basalt](https://github.com/jesdga95/basalt). Se distribuye bajo la [licencia MIT](../../LICENSE).
