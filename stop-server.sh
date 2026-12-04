#!/bin/sh
# Stop the 4gbVramStrata server this project runs and the engine it started, then free the card.
#
# Written for the desktop shortcut "Gemma — остановить" and called quietly by run-*.sh before switching models:
# only one 4gbVramStrata model can hold the 4 GB card at a time.
cd "/home/ilia/Документы/OpenCode/4gbVramStrata" || exit 1
HERE="/home/ilia/Документы/OpenCode/4gbVramStrata"

QUIET=0
if [ "$1" = "--quiet" ]; then
  QUIET=1
fi

log() {
  if [ "$QUIET" = 0 ]; then
    echo "$@"
  fi
}

list_server_pids() {
  for pid in $(pgrep -f "serve/server\.py" 2>/dev/null); do
    case "$pid" in ""|$$|$PPID) continue ;; esac
    cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
    cwd=$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)
    case "$cmd" in
      *"$HERE/serve/server.py"*) echo "$pid" ;;
      *) [ "$cwd" = "$HERE" ] && echo "$pid" ;;
    esac
  done | sort -u
}

list_engine_pids() {
  {
    pgrep -f "$HERE/engine-fourgbvram/strata-fourgbvram([[:space:]]|$)" 2>/dev/null
    pgrep -f "$HERE/build-dev/strata-fourgbvram([[:space:]]|$)" 2>/dev/null
    pgrep -f "$HERE/build-dev/strata([[:space:]]|$)" 2>/dev/null
    pgrep -f "$HERE/engine/strata([[:space:]]|$)" 2>/dev/null
  } | sort -u
}

found=0
srv_pids=$(list_server_pids)
if [ -n "$srv_pids" ]; then
  for pid in $srv_pids; do
    found=1
    log "stopping server $pid ..."
    kill -TERM "$pid" 2>/dev/null || true
  done

  # Wait up to 6 s for server.py to shut down cleanly and stop its child engine.
  for _ in 1 2 3 4 5 6; do
    [ -n "$(list_server_pids)" ] || break
    sleep 1
  done

  srv_pids=$(list_server_pids)
  if [ -n "$srv_pids" ]; then
    for pid in $srv_pids; do
      log "server $pid did not stop: killing it"
      kill -KILL "$pid" 2>/dev/null || true
    done
  fi
fi

# End any remaining engine binary belonging to this repository (e.g., if server was SIGKILLed).
eng_pids=$(list_engine_pids)
if [ -n "$eng_pids" ]; then
  for pid in $eng_pids; do
    found=1
    log "stopping engine $pid ..."
    kill -TERM "$pid" 2>/dev/null || true
  done

  for _ in 1 2 3; do
    [ -n "$(list_engine_pids)" ] || break
    sleep 1
  done

  eng_pids=$(list_engine_pids)
  if [ -n "$eng_pids" ]; then
    for pid in $eng_pids; do
      log "engine $pid did not stop: killing it"
      kill -KILL "$pid" 2>/dev/null || true
    done
  fi
fi

# Give the CUDA driver up to 2 s to finish releasing VRAM after process exit.
for _ in 1 2 3 4; do
  if [ -z "$(list_engine_pids)" ] && [ -z "$(list_server_pids)" ]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
      busy=$(nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -F "$HERE/" || true)
      [ -z "$busy" ] && break
    else
      break
    fi
  fi
  sleep 0.5
done

if [ "$found" = 0 ]; then
  log "Nothing to stop: no 4gbVramStrata server is running."
else
  log "Stopped."
fi

# Say what is left, so the card's state is known without another tool.
if [ "$QUIET" = 0 ] && command -v nvidia-smi >/dev/null 2>&1; then
  echo "VRAM in use now: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null)"
fi
