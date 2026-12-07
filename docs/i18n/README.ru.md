<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../media/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../media/logo-light.svg">
    <img alt="4gbVramStrata" src="../media/logo-dark.svg" width="520">
  </picture>

  <p>Запускайте локально большие языковые модели Mixture-of-Experts на 24B–40B+ на ноутбуке с 4 GB видеопамяти (Windows и Linux, CUDA 13) — с адаптивным кэшированием экспертов через PCIe, вариантами KV без потери точности и веб-интерфейсом с телеметрией в реальном времени.</p>

  <p><a href="../../README.md">English</a> · <strong>Русский</strong> · <a href="README.es.md">Español</a> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a></p>

  <p><strong>v0.1.68</strong> · CUDA 13 (<code>sm_75</code>–<code>sm_120</code>) · Windows и Linux · <a href="../../LICENSE">Лицензия MIT</a></p>
  <p><a href="#быстрый-старт">Быстрый старт</a> · <a href="#модели-и-скорость">Модели и скорость</a> · <a href="#документация">Документация</a> · <a href="#поддержка">Поддержка</a></p>
</div>

## Демонстрации в реальном времени

<div align="center">
  <img src="../media/demo-chat-16x9.gif" alt="Веб-интерфейс Basalt Chat в 4gbVramStrata запускает Gemma 4 26B-A4B на 4 GB VRAM" width="820">
  <p>Gemma 4 26B-A4B QAT-UD-Q4_K_XL работает локально на RTX 3050 Laptop 4 GB и генерирует ответ в реальном времени.</p>
  <img src="../media/demo-monitor-16x9.gif" alt="Панель Monitor в 4gbVramStrata с графиками Decode/Prefill и тепловой картой кэша экспертов" width="820">
  <p>Графики Decode/Prefill в реальном времени, показатели VRAM/RAM и шестиугольная карта кэша экспертов.</p>
</div>

## Быстрый старт

> **Впервые запускаете локальные модели?** Начните с [краткого руководства для начинающих](../QUICKSTART.md) — программировать не нужно.

| Windows | Linux |
| --- | --- |
| Скачайте последний ZIP → распакуйте → дважды щёлкните `START-HERE.bat` → откройте [127.0.0.1:8080](http://127.0.0.1:8080/) | Запустите `./setup.sh` → выберите модель → запустите `./run-<model>.sh` → откройте [127.0.0.1:8080](http://127.0.0.1:8080/) |

## Почему 4gbVramStrata

- **Запуск MoE-моделей с 4 GB VRAM:** адаптивное распределение промахов PCIe, перекрытие doorbell, пул CPU с учётом топологии, многотокенные ядра AVX2, предварительное квантование активаций на CPU и настройка загрузки `sm_86`.
- **Веб-интерфейс Basalt и API OpenAI:** чат с переключателем режима рассуждений, настройками сэмплирования для каждого чата, вложениями и инструментами MCP; телеметрия Monitor для `Decode`, `Prefill`, `Experts` и `Logs`; переключатель классического интерфейса; `/v1/chat/completions`.
- **Точность прежде всего:** по умолчанию используются варианты KV без потери точности — `FP16` для Gemma 4 и `FP8` для Inkling 2 Mini; качество проверяется 22-запросным [контрольным набором](../QUALITY-4GB.md).
- **Общее дерево исходников для Windows и Linux:** нативный движок C++/CUDA (`_WIN32` и Linux), синхронизируемый между [`RandoTeam/4gbVramStrata`](https://github.com/RandoTeam/4gbVramStrata) (Windows) и [`RandoTeam/4gbVramStrata-Linux`](https://github.com/RandoTeam/4gbVramStrata-Linux) (Linux).

## Модели и скорость

Поддерживаются 14 семейств моделей, сгруппированных по целевому аппаратному пути. Размеры квантования, оценки памяти и подробности совместимости приведены в [полном руководстве по моделям](../MODELS-4GB.md).

**Для повседневной работы на ноутбуках с 4–6 GB**

Gemma 4 26B-A4B · Clover-35B-A3B · Inkling 2 Mini · Flint 40B-A2.5B · LFM2.5-24B-A2B · Qwen3.6-35B-A3B · Ornith 1.5-35B-A3B · Tiel Coder 35B-A3B · MiniCPM-V 4.7 35B-A3B

**Для систем с RAM от 32 GB / рабочих станций или отдельного движка**

Qwen4-35B-A3B (`q4_lite` / `qwen4exp`) · Kolibri 1 (78B) · GLM 5.3 Flash (320B) · DeepSeek V4 Flash (284B) · Qwen3.8-Flash-Next (`flash_next`)

### Примерные результаты на эталонной системе

RTX 3050 Laptop 4 GB · Ryzen 5 5500U · 30 GB RAM. Скорость сильно зависит от режима питания ноутбука: автоматические запуски примерно при 40 W для GPU и `powersave` для CPU нельзя напрямую сравнивать с запусками на полной мощности. HTTP-чат и декодирование движка — разные нагрузки; скорость Windows не измерялась повторно после `v0.1.45-poly.10`.

| Модель | Статус эталонного результата | Примерный результат |
| --- | --- | --- |
| Gemma 4 26B-A4B QAT-UD-Q4_K_XL (14.7 GB) | **Установлена сейчас (активный эталон)** | `31.3 tok/s` HTTP-чат, Linux (`v0.1.66` зафиксирован) · среднее декодирование движка `37.13 tok/s` (`all9_geom 34.57`, Wave 2C-bis, 7 декабря, 40 W / `powersave`) · Prefill `471–735 tok/s` · контроль качества `21/22` |
| Qwen4-35B-A3B UD-Q3_K_XL | **Установлена — отдельный движок** | Оценка: 30.9 GB RAM / 2.4–3.5 GB VRAM. Путь `q4_lite` / `qwen4exp`: [руководство по Qwen4](../QWEN4-4GB.md) |
| Clover-35B-A3B-Preview APEX-I-NANOPLUS (12.6 GB) | **Исторический эталон** (`v0.1.66`) | Linux `39.2 tok/s` · история Windows `38.1 tok/s` · чтение промпта `542 tok/s` · контроль качества `22/22` |
| Inkling 2 Mini UD-Q4_K_XL (17 GB) | **Исторический эталон** (`v0.1.66`) | Linux `24.1 tok/s` · чтение промпта `214 tok/s` |
| Flint 40B-A2.5B UD-Q3_K_XL (17.2 GB) | **Исторический эталон** (Windows) | История Windows `21.9 tok/s` · чтение промпта `331 tok/s` · контроль качества `21/22` |

Полные измерения с указанием режима питания и результаты проверки качества: [BENCH-4GB.md](../BENCH-4GB.md) · [QUALITY-4GB.md](../QUALITY-4GB.md).

## Документация

| Руководство | Содержание |
| --- | --- |
| [Быстрый старт для начинающих](../QUICKSTART.md) | Установка в Windows из ZIP и настройка Linux, шаг за шагом |
| [Модели](../MODELS-4GB.md) | Поддерживаемые семейства, варианты квантования и совместимость |
| [Бенчмарки](../BENCH-4GB.md) | Измеренная производительность, настройки и режимы питания |
| [Контроль качества](../QUALITY-4GB.md) | Проверка качества на 22 запросах и результаты |
| [Qwen4 на 4 GB](../QWEN4-4GB.md) | Отдельный путь движка `q4_lite` |
| [Платформы](../PLATFORMS.md) | Что компилируется, запускается и поставляется |
| [Разработка](../DEVELOPMENT.md) | Рабочий процесс в репозитории и проверка изменений |
| [Релиз](../RELEASE.md) | Требования к выпуску и упаковке |
| [Методика тестирования](../TESTING-METHODOLOGY.md) | Правила бенчмарков, проверки качества и доказательств |
| [Указатель документации](../INDEX.md) | Полная карта документации проекта |

## Поддержка

<div align="center">
  <p>Проект создан, настроен и протестирован на одном ноутбуке с RTX 3050 и 4 GB. Если благодаря ему вам удалось запускать локальные MoE-модели, поддержите автора чашкой кофе:</p>
  <p>
    <a href="https://www.tbank.ru/cf/9YuuZydrQlI"><img src="../media/donate-tbank.svg" alt="Поддержать через Т-Банк"></a>
    <a href="../../DONATION.md#direct-banking-russia-cis-and-central-asia"><img src="../media/donate-kaspi.svg" alt="Поддержать через Kaspi"></a>
    <a href="../../DONATION.md#worldwide-support-direct-cryptocurrency"><img src="../media/donate-crypto.svg" alt="Поддержать криптовалютой"></a>
  </p>
  <p><a href="../../DONATION.md">Подробнее о пожертвованиях и других способах поддержки</a></p>
</div>

## Благодарности и лицензия

Создано на основе [Strata](https://github.com/Niko1221/Strata), [PolyStrata](https://github.com/VecSzn/PolyStrata) и [Basalt](https://github.com/jesdga95/basalt). Распространяется по условиям [лицензии MIT](../../LICENSE).
