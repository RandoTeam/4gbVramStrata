<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../media/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../media/logo-light.svg">
    <img alt="4gbVramStrata" src="../media/logo-dark.svg" width="520">
  </picture>

  <p>Exécutez localement des LLM Mixture-of-Experts de 24B à 40B+ sur un ordinateur portable doté de 4 Go de VRAM (Windows et Linux, CUDA 13), grâce à la mise en cache adaptative des experts via PCIe, aux options KV sans perte et à une interface Web de télémétrie en direct.</p>

  <p><a href="../../README.md">English</a> · <a href="README.ru.md">Русский</a> · <a href="README.es.md">Español</a> · <a href="README.de.md">Deutsch</a> · <strong>Français</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a></p>

  <p><strong>v0.1.69</strong> · CUDA 13 (<code>sm_75</code>–<code>sm_120</code>) · Windows et Linux · <a href="../../LICENSE">Licence MIT</a></p>
  <p><a href="#demarrage-rapide">Démarrage rapide</a> · <a href="#modeles-et-performances">Modèles et performances</a> · <a href="#documentation">Documentation</a> · <a href="#soutien">Soutien</a></p>
</div>

<a id="demonstrations-en-direct"></a>
## Démonstrations en direct

<div align="center">
  <img src="../media/demo-chat-16x9.gif" alt="Interface Basalt Chat de 4gbVramStrata en direct, exécutant Gemma 4 26B-A4B avec 4 Go de VRAM" width="820">
  <p>Gemma 4 26B-A4B QAT-UD-Q4_K_XL diffusé en local sur un RTX 3050 Laptop 4 GB.</p>
  <img src="../media/demo-monitor-16x9.gif" alt="Tableau de bord Monitor de 4gbVramStrata en direct, avec graphiques Decode/Prefill et carte thermique du cache d’experts" width="820">
  <p>Graphiques en temps réel de Decode/Prefill, VRAM/RAM et carte hexagonale du cache d’experts.</p>
</div>

<a id="demarrage-rapide"></a>
## Démarrage rapide

> **Vous débutez avec les modèles locaux ?** Commencez par le [guide de démarrage rapide pour débutants](../QUICKSTART.md) — aucune programmation requise.

| Windows | Linux |
| --- | --- |
| Téléchargez le dernier ZIP → décompressez-le → double-cliquez sur `START-HERE.bat` → ouvrez [127.0.0.1:8080](http://127.0.0.1:8080/) | Exécutez `./setup.sh` → choisissez un modèle → exécutez `./run-<model>.sh` → ouvrez [127.0.0.1:8080](http://127.0.0.1:8080/) |

## Pourquoi 4gbVramStrata

- **Exécution de MoE avec 4 GB de VRAM :** séparation adaptative des défauts PCIe, chevauchement doorbell, pool CPU tenant compte de la topologie, noyaux AVX2 multi-token, préquantification des activations sur CPU et réglage de l’occupation pour `sm_86`.
- **Interface Web Basalt en direct + API OpenAI :** discutez avec un bouton de réflexion, un échantillonnage par conversation, des pièces jointes et des outils MCP ; la télémétrie Monitor affiche `Decode`, `Prefill`, `Experts` et `Logs` ; bascule vers l’interface classique ; `/v1/chat/completions`.
- **Précision privilégiant la qualité :** valeurs KV par défaut sans perte — `FP16` pour Gemma 4 et `FP8` pour Inkling 2 Mini — vérifiées par le [contrôle qualité à 22 prompts](../QUALITY-4GB.md).
- **Un arbre de sources commun à Windows et Linux :** moteur natif C++/CUDA (`_WIN32` + Linux), synchronisé entre [`RandoTeam/4gbVramStrata`](https://github.com/RandoTeam/4gbVramStrata) (Windows) et [`RandoTeam/4gbVramStrata-Linux`](https://github.com/RandoTeam/4gbVramStrata-Linux) (Linux).

<a id="modeles-et-performances"></a>
## Modèles et performances

Quatorze familles de modèles prises en charge, regroupées selon le parcours matériel visé. Consultez le [guide complet des modèles](../MODELS-4GB.md) pour connaître les tailles de quantification, les estimations de mémoire et les détails de compatibilité.

**Modèles adaptés à un usage quotidien sur portable 4–6 GB**

Gemma 4 26B-A4B · Clover-35B-A3B · Inkling 2 Mini · Flint 40B-A2.5B · LFM2.5-24B-A2B · Qwen3.6-35B-A3B · Ornith 1.5-35B-A3B · Tiel Coder 35B-A3B · MiniCPM-V 4.7 35B-A3B

**RAM 32 GB+ / station de travail ou moteur séparé**

Qwen4-35B-A3B (`q4_lite` / `qwen4exp`) · Kolibri 1 (78B) · GLM 5.3 Flash (320B) · DeepSeek V4 Flash (284B) · Qwen3.8-Flash-Next (`flash_next`)

### Résultats de référence approximatifs

RTX 3050 Laptop 4 GB · Ryzen 5 5500U · 30 GB de RAM. Les performances dépendent fortement de l’enveloppe de puissance de l’ordinateur portable : les exécutions automatisées proches de 40 W GPU / CPU `powersave` ne sont pas comparables aux exécutions à pleine puissance. Le chat HTTP et le décodage du moteur sont des charges différentes ; les performances Windows n’ont pas été mesurées à nouveau depuis `v0.1.45-poly.10`.

| Modèle | État de référence | Résultat approximatif |
| --- | --- | --- |
| Gemma 4 26B-A4B QAT-UD-Q4_K_XL (14.7 GB) | **Installé actuellement (référence active)** | Chat HTTP à `31.3 tok/s`, Linux (`v0.1.66` figé) · décodage moyen du moteur à `37.13 tok/s` (`all9_geom 34.57`, Wave 2C-bis du 7 déc., 40 W / `powersave`) · préremplissage à `471–735 tok/s` · contrôle qualité `21/22` |
| Qwen4-35B-A3B UD-Q3_K_XL | **Installé — moteur séparé** | Estimation de 30.9 GB de RAM / 2.4–3.5 GB de VRAM. Parcours `q4_lite` / `qwen4exp` : [guide Qwen4](../QWEN4-4GB.md) |
| Clover-35B-A3B-Preview APEX-I-NANOPLUS (12.6 GB) | **Référence historique** (`v0.1.66`) | `39.2 tok/s` Linux · historique Windows à `38.1 tok/s` · prompt à `542 tok/s` · contrôle qualité `22/22` |
| Inkling 2 Mini UD-Q4_K_XL (17 GB) | **Référence historique** (`v0.1.66`) | `24.1 tok/s` Linux · prompt à `214 tok/s` |
| Flint 40B-A2.5B UD-Q3_K_XL (17.2 GB) | **Référence historique** (Windows) | Historique Windows à `21.9 tok/s` · prompt à `331 tok/s` · contrôle qualité `21/22` |

Mesures complètes avec enveloppes de puissance et résultats qualité : [BENCH-4GB.md](../BENCH-4GB.md) · [QUALITY-4GB.md](../QUALITY-4GB.md).

<a id="documentation"></a>
## Documentation

| Guide | Contenu |
| --- | --- |
| [Démarrage rapide pour débutants](../QUICKSTART.md) | Installation Windows ZIP et Linux, étape par étape |
| [Modèles](../MODELS-4GB.md) | Familles prises en charge, quantifications et compatibilité |
| [Benchmarks](../BENCH-4GB.md) | Performances mesurées, réglages et enveloppes de puissance |
| [Contrôle qualité](../QUALITY-4GB.md) | Contrôle qualité à 22 prompts et résultats |
| [Qwen4 sur 4 GB](../QWEN4-4GB.md) | Parcours moteur séparé `q4_lite` |
| [Plateformes](../PLATFORMS.md) | Ce qui se compile, s’exécute et est distribué |
| [Développement](../DEVELOPMENT.md) | Flux de travail du dépôt et vérification |
| [Publication](../RELEASE.md) | Contrat de publication et empaquetage |
| [Méthodologie de test](../TESTING-METHODOLOGY.md) | Règles des benchmarks, de la qualité et des preuves |
| [Index de la documentation](../INDEX.md) | Vue complète de la documentation du projet |

<a id="soutien"></a>
## Soutien

<div align="center">
  <p>Conçu, réglé et évalué sur un seul ordinateur portable RTX 3050 de 4 GB — si cela vous a permis d’exécuter des modèles MoE localement, vous pouvez nous offrir un café :</p>
  <p>
    <a href="https://www.tbank.ru/cf/9YuuZydrQlI"><img src="../media/donate-tbank.svg" alt="Faire un don avec T-Bank"></a>
    <a href="../../DONATION.md#direct-banking-russia-cis-and-central-asia"><img src="../media/donate-kaspi.svg" alt="Faire un don avec Kaspi"></a>
    <a href="../../DONATION.md#worldwide-support-direct-cryptocurrency"><img src="../media/donate-crypto.svg" alt="Faire un don en cryptomonnaie"></a>
  </p>
  <p><a href="../../DONATION.md">Détails des dons et autres moyens de soutenir le projet</a></p>
</div>

## Crédits et licence

Basé sur [Strata](https://github.com/Niko1221/Strata), [PolyStrata](https://github.com/VecSzn/PolyStrata) et [Basalt](https://github.com/jesdga95/basalt). Distribué sous licence [MIT](../../LICENSE).
