# Quickstart: chat with a large model on a 4 GB NVIDIA GPU

Welcome! You do not need to know C++ or how to compile software. Follow the path for your computer and the setup menu
will guide you through the first launch.

## Who and what this needs

- **Windows 10/11 or Ubuntu/Linux** on a laptop or desktop with an NVIDIA GPU and **4 GB or more of video memory**
  (VRAM). Examples include an RTX 3050 Laptop, GTX 1650, RTX 2050, RTX 3050, or RTX 4050.
- **16–32 GB of regular system memory (RAM)**. Some models need more; check their row in
  [MODELS-4GB.md](MODELS-4GB.md).
- **About 15–20 GB of free SSD space** for a recommended first model and the application. Model files are large, so
  choose a drive with enough room for the model you select.

These models are larger than the GPU's memory. The fast, active layers and cache stay on the GPU; other model experts
are kept in regular RAM where possible and loaded from the SSD when needed. This is how a 26B–35B model can run on a
4 GB GPU. The GPU does not need to hold the whole model at once.

## Recommended first models

- **Gemma 4 26B-A4B QAT-UD-Q4_K_XL** — about 15 GB to download; a good everyday choice for reasoning and chat.
- **Clover-35B-A3B-Preview, APEX-I-NANOPLUS** — about 13 GB; the lightest recommended option for a PC with 16 GB RAM.
- **Qwen4-35B-A3B** — about 31 GB; choose this on a PC with 32 GB or more RAM.

See [MODELS-4GB.md](MODELS-4GB.md) for model sizes and compatibility details.

## Path A — Windows (no coding needed)

1. Open the [latest GitHub release](https://github.com/RandoTeam/4gbVramStrata/releases/latest) and download its
   Windows ZIP file.
2. Unzip the downloaded file into a folder.
3. Double-click `START-HERE.bat`.
4. Choose a model in the setup menu. Setup downloads the model and prepares the application; the first download and
   load can take a while.
5. When setup finishes, open <http://127.0.0.1:8080/> in your browser. Setup may open it for you.

To start again later, double-click the generated `run-*.bat` launcher or the desktop shortcut, if one was created.
To update an existing installation, run `UPDATE.bat`.

## Path B — Linux (one command)

Open Terminal and paste this command:

```sh
git clone https://github.com/RandoTeam/4gbVramStrata-Linux.git && cd 4gbVramStrata-Linux && ./setup.sh
```

Choose a model when the setup menu asks. When setup is done, launch it with the generated `./run-<model>.sh` script,
then open <http://127.0.0.1:8080/> in your browser. To update later, run `./update.sh` from the project folder.

## Tour of the interface

Open <http://127.0.0.1:8080/> while the application is running.

### Chat tab

![Preview of the chat tab](media/screen-chat-16x9.png)

*The Chat tab: choose whether the model thinks before answering, adjust sampling and system settings, or attach a file.*

- **Thinking On/Off:** turn it **Off** for faster, direct replies.
- **Sampling & system:** open this area to adjust response behavior or system instructions.
- **+ Attach:** add a file to your message.
- **`max_tokens`:** when reasoning is on, set this to **2000 or more** to leave room for the final answer as well as
  the model's reasoning.

### Monitor tab

![Preview of the monitor tab](media/screen-monitor-16x9.png)

*The Monitor tab: see live speeds, memory use, and what the model is doing.*

- **Decode** and **Prefill** show live token-per-second (`tok/s`) sparklines. Decode is answer generation; prefill is
  reading your prompt.
- The **Expert Cache** map shows how model experts are using **VRAM** and **CPU·RAM**.
- **Requests**, **Slots**, **Hardware**, and **Logs** open more monitoring details.
- Use **Classic UI** in the top bar to switch to the classic interface.

## Quick troubleshooting

- **Port 8080 is already in use:** another copy may still be running. Stop it with `Ctrl+C` in its terminal before
  starting the application again.
- **The model feels slow on battery:** connect the laptop to its charger and switch off battery saver or powersave
  mode. Laptop power-saving can slow both the GPU and CPU.
- **To stop cleanly:** press `Ctrl+C` in the terminal or command window running the server.

For more help, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [INSTALL.md](INSTALL.md),
[FAQ.md](FAQ.md), [BENCH-4GB.md](BENCH-4GB.md), and the [project README](../README.md).
