<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../media/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../media/logo-light.svg">
    <img alt="4gbVramStrata" src="../media/logo-dark.svg" width="520">
  </picture>

  <p>適応型PCIeエキスパートキャッシュ、ロスレスKVオプション、リアルタイムテレメトリーWeb UIを備え、VRAM 4 GBのノートPC（WindowsおよびLinux、CUDA 13）で24B～40B+のMixture-of-Experts LLMをローカル実行できます。</p>

  <p><a href="../../README.md">English</a> · <a href="README.ru.md">Русский</a> · <a href="README.es.md">Español</a> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <a href="README.zh-CN.md">简体中文</a> · <strong>日本語</strong></p>

  <p><strong>v0.1.69</strong> · CUDA 13 (<code>sm_75</code>–<code>sm_120</code>) · Windows・Linux · <a href="../../LICENSE">MITライセンス</a></p>
  <p><a href="#kuikku-sutaato">クイックスタート</a> · <a href="#moderu-to-sokudo">モデルと速度</a> · <a href="#dokyumento">ドキュメント</a> · <a href="#sapoto">サポート</a></p>
</div>

<a id="raibu-demo"></a>
## ライブデモ

<div align="center">
  <img src="../media/demo-chat-16x9.gif" alt="4 GB VRAMでGemma 4 26B-A4Bを実行する4gbVramStrataのライブBasalt Chat UI" width="820">
  <p>RTX 3050 Laptop 4 GBでGemma 4 26B-A4B QAT-UD-Q4_K_XLをローカルストリーミング実行。</p>
  <img src="../media/demo-monitor-16x9.gif" alt="Decode/Prefillグラフとエキスパートキャッシュのヒートマップを表示する4gbVramStrataのライブMonitorダッシュボード" width="820">
  <p>Decode/Prefillのリアルタイムスパークライン、VRAM/RAM使用量、六角形のエキスパートキャッシュマップ。</p>
</div>

<a id="kuikku-sutaato"></a>
## クイックスタート

> **ローカルモデルを初めて使いますか？** コーディング不要の[初心者向けクイックスタートガイド](../QUICKSTART.md)から始めてください。

| Windows | Linux |
| --- | --- |
| 最新のZIPをダウンロード → 展開 → `START-HERE.bat`をダブルクリック → [127.0.0.1:8080](http://127.0.0.1:8080/)を開く | `./setup.sh`を実行 → モデルを選択 → `./run-<model>.sh`を実行 → [127.0.0.1:8080](http://127.0.0.1:8080/)を開く |

## 4gbVramStrataを選ぶ理由

- **VRAM 4 GBでのMoE実行：** PCIeミスの適応的な分割、doorbellオーバーラップ、トポロジー対応CPUプール、AVX2マルチトークンカーネル、CPUアクティベーションの事前量子化、`sm_86`向け占有率チューニング。
- **ライブBasalt Web UI + OpenAI API：** 思考切替、チャットごとのサンプリング、添付ファイル、MCPツールに対応したチャット；Monitorテレメトリーでは`Decode`、`Prefill`、`Experts`、`Logs`を表示；クラシックUIへの切替；`/v1/chat/completions`。
- **品質を優先した精度：** デフォルトのKVはロスレス（Gemma 4は`FP16`、Inkling 2 Miniは`FP8`）で、22プロンプトの[品質ゲート](../QUALITY-4GB.md)で検証済み。
- **WindowsとLinuxで共有する単一のソースツリー：** ネイティブC++/CUDAエンジン（`_WIN32` + Linux）を[`RandoTeam/4gbVramStrata`](https://github.com/RandoTeam/4gbVramStrata)（Windows）と[`RandoTeam/4gbVramStrata-Linux`](https://github.com/RandoTeam/4gbVramStrata-Linux)（Linux）で同期。

<a id="moderu-to-sokudo"></a>
## モデルと速度

対応する14のモデルファミリーを、想定するハードウェア構成ごとに分類しています。量子化サイズ、メモリー推定、互換性の詳細は[モデルガイド全文](../MODELS-4GB.md)を参照してください。

**ノートPC 4–6 GBでの日常利用向け**

Gemma 4 26B-A4B · Clover-35B-A3B · Inkling 2 Mini · Flint 40B-A2.5B · LFM2.5-24B-A2B · Qwen3.6-35B-A3B · Ornith 1.5-35B-A3B · Tiel Coder 35B-A3B · MiniCPM-V 4.7 35B-A3B

**RAM 32 GB+ / ワークステーションまたは別エンジン**

Qwen4-35B-A3B (`q4_lite` / `qwen4exp`) · Kolibri 1 (78B) · GLM 5.3 Flash (320B) · DeepSeek V4 Flash (284B) · Qwen3.8-Flash-Next (`flash_next`)

### おおよその参考結果

RTX 3050 Laptop 4 GB · Ryzen 5 5500U · RAM 30 GB。速度はノートPCの電力設定に大きく左右されます。GPU約40 W / CPU `powersave`での自動実行結果は、最大電力での実行結果とは比較できません。HTTPチャットとエンジンのデコードは異なる負荷です。Windowsの性能は`v0.1.45-poly.10`以降、再測定されていません。

| モデル | 参考状況 | おおよその結果 |
| --- | --- | --- |
| Gemma 4 26B-A4B QAT-UD-Q4_K_XL (14.7 GB) | **現在インストール済み（有効な基準）** | Linux HTTPチャット `31.3 tok/s`（固定済み`v0.1.66`）· エンジンデコード平均 `37.13 tok/s`（`all9_geom 34.57`、12月7日 Wave 2C-bis、40 W / `powersave`）· Prefill `471–735 tok/s` · 品質ゲート `21/22` |
| Qwen4-35B-A3B UD-Q3_K_XL | **インストール済み — 別エンジン** | RAM 30.9 GB / VRAM 2.4–3.5 GBの推定値。`q4_lite` / `qwen4exp`経路：[Qwen4ガイド](../QWEN4-4GB.md) |
| Clover-35B-A3B-Preview APEX-I-NANOPLUS (12.6 GB) | **過去の参考値**（`v0.1.66`） | Linux `39.2 tok/s` · Windows過去値 `38.1 tok/s` · プロンプト `542 tok/s` · 品質ゲート `22/22` |
| Inkling 2 Mini UD-Q4_K_XL (17 GB) | **過去の参考値**（`v0.1.66`） | Linux `24.1 tok/s` · プロンプト `214 tok/s` |
| Flint 40B-A2.5B UD-Q3_K_XL (17.2 GB) | **過去の参考値**（Windows） | Windows過去値 `21.9 tok/s` · プロンプト `331 tok/s` · 品質ゲート `21/22` |

電力設定を明記した全測定結果と品質結果：[BENCH-4GB.md](../BENCH-4GB.md) · [QUALITY-4GB.md](../QUALITY-4GB.md)。

<a id="dokyumento"></a>
## ドキュメント

| ガイド | 内容 |
| --- | --- |
| [初心者向けクイックスタート](../QUICKSTART.md) | Windows ZIPとLinuxのセットアップを手順ごとに説明 |
| [モデル](../MODELS-4GB.md) | 対応ファミリー、量子化、互換性 |
| [ベンチマーク](../BENCH-4GB.md) | 実測性能、設定、電力条件 |
| [品質ゲート](../QUALITY-4GB.md) | 22プロンプトの品質チェックと結果 |
| [4 GBでのQwen4](../QWEN4-4GB.md) | 別系統の`q4_lite`エンジン |
| [プラットフォーム](../PLATFORMS.md) | コンパイル可能、実行可能、配布対象の範囲 |
| [開発](../DEVELOPMENT.md) | リポジトリーのワークフローと検証 |
| [リリース](../RELEASE.md) | リリースの契約とパッケージ化 |
| [テスト方法](../TESTING-METHODOLOGY.md) | ベンチマーク、品質、根拠に関するルール |
| [ドキュメント一覧](../INDEX.md) | プロジェクト文書の全体マップ |

<a id="sapoto"></a>
## サポート

<div align="center">
  <p>VRAM 4 GBのRTX 3050ノートPC 1台で開発、調整、ベンチマークを行いました。お使いの環境でMoEモデルをローカル実行できたら、コーヒーをごちそういただけると嬉しいです。</p>
  <p>
    <a href="https://www.tbank.ru/cf/9YuuZydrQlI"><img src="../media/donate-tbank.svg" alt="T-Bankで寄付"></a>
    <a href="../../DONATION.md#direct-banking-russia-cis-and-central-asia"><img src="../media/donate-kaspi.svg" alt="Kaspiで寄付"></a>
    <a href="../../DONATION.md#worldwide-support-direct-cryptocurrency"><img src="../media/donate-crypto.svg" alt="暗号資産で寄付"></a>
  </p>
  <p><a href="../../DONATION.md">寄付の詳細とその他の支援方法</a></p>
</div>

## クレジットとライセンス

[Strata](https://github.com/Niko1221/Strata)、[PolyStrata](https://github.com/VecSzn/PolyStrata)、[Basalt](https://github.com/jesdga95/basalt)をベースに構築。[MITライセンス](../../LICENSE)のもとで公開しています。
