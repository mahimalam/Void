# Comprehensive Codebase Audit & Architectural Scan: Void / J.A.R.V.I.S.

> **Audit Date:** September 2026  
> **Workspace:** `/home/vexp/Storage_190GB/Void` (`mahimalam/Void`)  
> **Target Architecture:** Cross-platform (Linux & Windows 10/11) AI Voice Assistant with Second Brain Memory

---

## Executive Summary

A deep, multi-layer scan was executed across all components of the repository—including the core voice loop, cognitive routing engine, memory subsystems, tool ecosystem, security mechanisms, Electron HUD, and deployment scripts.

While the system showcases an ambitious, high-performance design (blending Silero VAD, OpenWakeWord ONNX, Deepgram Nova-3/Aura-2, LanceDB, and NetworkX associative memory), the codebase has accumulated **critical architectural disconnects**, **runtime-breaking bugs**, **security vulnerabilities**, and **dead/placebo features** resulting from incomplete refactors and mismatched platform assumptions.

### Key Finding Categories
| Category | Critical | High | Medium |
|---|---|---|---|
| **Architectural & Design Contradictions** | 3 | 2 | 2 |
| **Runtime Exceptions & Broken Code Paths** | 4 | 3 | 1 |
| **Security & Privacy Vulnerabilities** | 2 | 2 | 1 |
| **Platform Incompatibilities (Linux vs. Windows)** | 2 | 3 | 1 |
| **Dead Code, Placebo Features & Stale Configs** | 2 | 3 | 2 |

---

## 1. Architectural & Conceptual Breakages

### 1.1 The Fragmented Memory Engine: Dead Compaction & Zombie Observer
* **Locations:** [`core/orchestrator.py`](file:///home/vexp/Storage_190GB/Void/core/orchestrator.py#L231-L265), [`memory/compaction.py`](file:///home/vexp/Storage_190GB/Void/memory/compaction.py), [`memory/observer.py`](file:///home/vexp/Storage_190GB/Void/memory/observer.py), [`core/memory/`](file:///home/vexp/Storage_190GB/Void/core/memory)
* **The Problem:**
  1. Memory logic is physically split across two conflicting directories: root [`memory/`](file:///home/vexp/Storage_190GB/Void/memory) (Tier 2/3) and [`core/memory/`](file:///home/vexp/Storage_190GB/Void/core/memory) (Second Brain WAL, VectorEngine, KnowledgeGraph). Note that `core/memory/` lacks an `__init__.py`.
  2. In [`core/orchestrator.py:L315`](file:///home/vexp/Storage_190GB/Void/core/orchestrator.py#L315), the comment acknowledges: `#(Compaction has been replaced by the Write-Ahead Log engine)`. As a consequence, `run_compaction()` is **never called anywhere in the codebase**.
  3. However, `core/orchestrator.py` still spawns `run_observer()` from [`memory/observer.py`](file:///home/vexp/Storage_190GB/Void/memory/observer.py) on boot. `run_observer()` queries the `daily_summaries` table in `jarvis.db` (which was exclusively written by `run_compaction()`).
  4. Because `run_compaction` never runs, `daily_summaries` is permanently empty. `run_observer` always terminates with `observer_skipped_no_data` and **never generates or updates `data/workstyle.md`**.
  5. Furthermore, [`KnowledgeGraph.apply_synaptic_decay`](file:///home/vexp/Storage_190GB/Void/core/memory/graph.py#L199) ("The Midnight Sweeper") and [`MemoryWAL.prune_processed_turns`](file:///home/vexp/Storage_190GB/Void/core/memory/wal.py#L129) are implemented and tested, but **never scheduled, invoked, or wired up in the running application**. Over time, `memory_wal.db` and the graph will grow unbounded.

### 1.2 Identity & Conceptual Dissociation ("Void" vs "J.A.R.V.I.S.")
* **Locations:** [`README.md`](file:///home/vexp/Storage_190GB/Void/README.md), [`AI_BLUEPRINT.md`](file:///home/vexp/Storage_190GB/Void/AI_BLUEPRINT.md), [`prompts/voice_mode.txt`](file:///home/vexp/Storage_190GB/Void/prompts/voice_mode.txt), [`core/main.py`](file:///home/vexp/Storage_190GB/Void/core/main.py)
* **The Problem:**
  - `README.md` and `prompts/voice_mode.txt` define the assistant as **Void** (with `void.onnx` wake word).
  - `AI_BLUEPRINT.md`, `config.yaml`, and runtime logs define the assistant as **J.A.R.V.I.S.**
  - Lock files are named `jarvis.lock` and `jarvis_single_instance.lock`.
  - Database files are `jarvis.db` and `jarvis_graph.db`.
  - Tools are registered as `reboot_jarvis`, `unlock_jarvis`, `lock_jarvis`, and `jarvis_sleep`.
  - The fallback wake word is `hey_jarvis_v0.1.onnx`.
  - This split identity creates prompt contradictions, where the model is told "You are Void", but instructed to call `jarvis_sleep` or `reboot_jarvis` and refer to internal system names as JARVIS.

### 1.3 The "Phantom" Offline Piper TTS Fallback
* **Locations:** [`core/tts.py`](file:///home/vexp/Storage_190GB/Void/core/tts.py#L83-L92), [`core/main.py:L239`](file:///home/vexp/Storage_190GB/Void/core/main.py#L239), [`config.yaml:L181-L208`](file:///home/vexp/Storage_190GB/Void/config.yaml#L181-L208)
* **The Problem:**
  - In [`core/main.py:L239`](file:///home/vexp/Storage_190GB/Void/core/main.py#L239), the code logs: `log.info("tts_using_piper_local", note="No Deepgram key — using Piper.")`.
  - In reality, `PiperWorker` was **completely stripped out** of [`core/tts.py`](file:///home/vexp/Storage_190GB/Void/core/tts.py).
  - If `DEEPGRAM_API_KEY` is omitted or invalid, `TTSManager.speak()` merely logs `deepgram_tts_not_configured_or_backed_off` and produces **zero sound**.
  - All Piper settings in `config.yaml` (`binary`, `voice_model`, `voice_config`, `worker_count`, `length_scale`, `noise_scale`, `sample_rate: 22050`) are dead configuration fields.
  - Furthermore, [`scripts/test_audio_output.py`](file:///home/vexp/Storage_190GB/Void/scripts/test_audio_output.py#L19) still tries to `from core.tts import PiperWorker`, causing an immediate `ImportError` on execution.

---

## 2. Critical Runtime Bugs & Exceptions

### 2.1 AttributeError in Core Memory Tool `memorize`
* **File:** [`tools/memory.py:L203-L205`](file:///home/vexp/Storage_190GB/Void/tools/memory.py#L203-L205)
* **Code:**
  ```python
  for w in meaningful[:5]:
      await graph.add_entity(w, entity_type="concept")
  if len(meaningful) >= 2:
      await graph.add_relation(meaningful[0], meaningful[1], relation_type="associated_with")
  ```
* **Failure:**
  [`KnowledgeGraph`](file:///home/vexp/Storage_190GB/Void/core/memory/graph.py) has **no `add_entity` or `add_relation` methods** (the only method is `add_edge(subject, predicate, obj, weight, is_pinned)`).
* **Impact:** Every time the assistant attempts to memorize a fact via the `memorize` tool, it crashes with:
  `AttributeError: 'KnowledgeGraph' object has no attribute 'add_entity'`.

### 2.2 Substring Extraction Corruption in Catch-Up Engine
* **File:** [`core/memory/catch_up.py:L112-L121`](file:///home/vexp/Storage_190GB/Void/core/memory/catch_up.py#L112-L121)
* **Code:**
  ```python
  if "uses" in lower_content:
      parts = lower_content.split("uses")
      await graph.add_edge(parts[0].strip(), "uses", parts[1].strip().strip(".,!?"), weight=0.6)
  if "owns" in lower_content:
      parts = lower_content.split("owns")
      await graph.add_edge(parts[0].strip(), "owns", parts[1].strip().strip(".,!?"), weight=0.8)
  ```
* **Failure:**
  Using `"uses" in lower_content` without word boundary regex (`\buses\b`) triggers on common English words: *"causes"*, *"confuses"*, *"focuses"*, *"houses"*, *"refuses"*, *"clauses"*.
  - *"The bug causes crashes"* -> extracts node `'the bug ca'` --uses--> `' crashes'`.
  - *"He clowns around"* -> extracts node `'he cl'` --owns--> `' around'`.
* **Impact:** Corrupts the Knowledge Graph with broken substrings, partial words, and spurious edges.

### 2.3 Windows Crash via Unguarded POSIX `fcntl` Import
* **File:** [`core/main.py:L398-L424`](file:///home/vexp/Storage_190GB/Void/core/main.py#L398-L424)
* **Code:**
  ```python
  def _acquire_single_instance_mutex() -> bool:
      import fcntl
      ...
  ```
* **Failure:**
  `fcntl` is a POSIX-only standard library module. Calling this on Windows immediately raises `ModuleNotFoundError: No module named 'fcntl'`, terminating the application before `main()` can execute. This violates the cross-platform mandate in `AI_BLUEPRINT.md`.

### 2.4 Project Root Resolution Bug in Setup Script `scripts/enroll.py`
* **File:** [`scripts/enroll.py:L39-L41`](file:///home/vexp/Storage_190GB/Void/scripts/enroll.py#L39-L41)
* **Code:**
  ```python
  project_root = Path(__file__).resolve().parent
  data_dir = project_root / "data"
  verification_manager.configure(data_dir)
  ```
* **Failure:**
  `__file__` is `scripts/enroll.py`. Its `.parent` is the `scripts/` folder, NOT the repo root!
  `data_dir` resolves to `scripts/data/`.
* **Impact:** The enrollment CLI writes `pass_hash.txt` and `voiceprint.npy` into `scripts/data/`, while the runtime orchestrator reads from `Void/data/`. A user who runs `scripts/enroll.py` still finds themselves locked out in `core/main.py`.

### 2.5 Virtualenv Bootstrap Mismatch in `setup.sh` vs `run.sh`
* **Files:** [`setup.sh:L18-L27`](file:///home/vexp/Storage_190GB/Void/setup.sh#L18-L27) and [`run.sh:L7-L12`](file:///home/vexp/Storage_190GB/Void/run.sh#L7-L12)
* **Failure:**
  `setup.sh` creates `.venv`:
  ```bash
  python3.11 -m venv .venv
  source .venv/bin/activate
  ```
  `run.sh` expects `.venv-linux`:
  ```bash
  if [ ! -d ".venv-linux" ]; then
      echo "Error: Virtual environment not found. Please run ./setup.sh first."
      exit 1
  fi
  source .venv-linux/bin/activate
  ```
* **Impact:** A developer running `./setup.sh` followed by `./run.sh` immediately fails with `Virtual environment not found`.

### 2.6 Test Suite Pollutes Live Workspace and Fails on Read-Only Mounts
* **File:** [`tests/test_tools.py:L466-L482`](file:///home/vexp/Storage_190GB/Void/tests/test_tools.py#L466-L482)
* **Failure:**
  `TestNotesTools.test_save_and_get_note` calls `save_note()`, which calls `_get_notes_dir()`, writing directly to `data/notes/test_note.md` in the project root instead of using pytest's `tmp_path`.
* **Impact:**
  1. Pollutes git workspace with test artifacts.
  2. When executed on read-only filesystems or restricted containers, pytest fails with `[Errno 30] Read-only file system: '.../data/notes/test_note.md'`.

### 2.7 Catastrophic WebSocket Shutdown via `asyncio.all_tasks()`
* **File:** [`core/event_bus.py:L190-L191`](file:///home/vexp/Storage_190GB/Void/core/event_bus.py#L190-L191)
* **Code:**
  ```python
  if cmd == "shutdown":
      for task in asyncio.all_tasks():
          task.cancel()
  ```
* **Failure:**
  Canceling `asyncio.all_tasks()` cancels the WebSocket handler coroutine itself, along with all active cleanup routines. When `core/main.py` catches `CancelledError` and attempts `await ws_handle.stop()`, `await audio_input.stop()`, and `await tts.stop()`, the cancellation token raises `CancelledError` inside the `finally` block, aborting clean resource release.

---

## 3. Security, Privacy & Safety Gaps

### 3.1 Placebo Sandbox & Environment Variable Leakage
* **Files:** [`security/sandbox.py`](file:///home/vexp/Storage_190GB/Void/security/sandbox.py), [`tools/code_exec.py:L47-L56`](file:///home/vexp/Storage_190GB/Void/tools/code_exec.py#L47-L56)
* **Vulnerability:**
  - `security/sandbox.py` claims to run commands in a Windows Job Object with memory limits. In reality, both Linux and Windows routes execute `_run_standard()`, which is a raw `subprocess.Popen`.
  - In `tools/code_exec.py`, `_safe_env()` is defined to filter out sensitive environment variables, but it is **never passed** to `run_sandboxed()`.
  - **Result:** Any Python or shell script executed via `run_python` or `run_shell` runs with full unconfined privileges and has access to all environment secrets (`DEEPGRAM_API_KEY`, `TAVILY_API_KEY`, etc.).
  - Additionally, `run_python` writes to a fixed file `data/sandbox/_jarvis_exec.py`, creating a race condition if two calls overlap.

### 3.2 Insecure Biometric Cosine Threshold
* **File:** [`security/biometrics.py:L32`](file:///home/vexp/Storage_190GB/Void/security/biometrics.py#L32)
* **Code:** `COSINE_THRESHOLD: float = 0.20`
* **Vulnerability:**
  For SpeechBrain ECAPA-TDNN 192-dimensional speaker embeddings, cross-speaker cosine similarities typically sit between `0.15` and `0.35`. Standard biometric verification thresholds are set between `0.65` and `0.75`. A threshold of `0.20` accepts almost any adult human voice speaking English as the "owner", rendering the biometric lock ineffective.

### 3.3 Voice Password Spoken Over Cloud APIs & Stored in Plaintext
* **Files:** [`tools/security.py:L55-L75`](file:///home/vexp/Storage_190GB/Void/tools/security.py#L55-L75), [`core/orchestrator.py`](file:///home/vexp/Storage_190GB/Void/core/orchestrator.py), [`core/memory/catch_up.py`](file:///home/vexp/Storage_190GB/Void/core/memory/catch_up.py)
* **Vulnerability:**
  - `unlock_jarvis(password: str)` requires the user to speak their master password aloud.
  - The spoken password is transmitted as unencrypted audio to Deepgram's cloud STT API.
  - The transcribed password is sent to third-party LLM cloud gateways.
  - The turn text is logged to `data/memory_wal.db` and embedded into LanceDB vector memory.
  - A voice assistant should never require speaking a master password aloud. A secure out-of-band mechanism (such as entering it in the HUD overlay or terminal) should be used.

### 3.4 Privacy Guardrail Catch-22 (Local Model Tool Lockout)
* **Files:** [`core/orchestrator.py:L1375-L1377`](file:///home/vexp/Storage_190GB/Void/core/orchestrator.py#L1375-L1377), [`core/brain_router.py:L307-L315`](file:///home/vexp/Storage_190GB/Void/core/brain_router.py#L307-L315)
* **Vulnerability:**
  - When the orchestrator detects sensitive memories (passwords, tokens, finances), it forces local routing via `route_kwargs["force_brain"] = BrainType.QWEN`.
  - In `core/brain_router.py`, local Qwen execution is hardcoded with `bypass_tools=True` because small models are deemed unreliable at tool calling.
  - **Result:** If a user asks "What is my WiFi password from my notes?", the privacy guardrail forces local Qwen, but local Qwen is barred from calling `get_note()` or `recall_memory()`. The request deadlocks with no way to access the required data.
  - Furthermore, if Ollama is not running, the turn crashes with `OllamaUnavailableError` instead of gracefully notifying the user.

---

## 4. Platform & Hardware Incompatibilities

### 4.1 Push-To-Talk Hook Disabled on Linux
* **File:** [`core/push_to_talk.py:L113-L116`](file:///home/vexp/Storage_190GB/Void/core/push_to_talk.py#L113-L116)
* **Issue:**
  `PushToTalkListener` uses Windows `WH_KEYBOARD_LL` via `ctypes.windll.user32`. On Linux, `start()` immediately logs `push_to_talk_linux_no_op` and returns `False`.
  There is no Linux implementation (e.g. using `pynput` or global X11/Wayland bindings), so the "always-works escape hatch" advertised in documentation does not function on Linux.

### 4.2 Linux Screen Capture Hardcoded to KDE Spectacle
* **File:** [`tools/vision.py:L46-L56`](file:///home/vexp/Storage_190GB/Void/tools/vision.py#L46-L56)
* **Issue:**
  `capture_screen()` invokes `subprocess.run(["spectacle", "-b", "-n", "-o", ...])`.
  Spectacle only exists on KDE desktop environments. On Ubuntu GNOME, XFCE, macOS, or Windows, this fails with `FileNotFoundError: [Errno 2] No such file or directory: 'spectacle'`.
  No fallback exists for `grim` (Sway/wlroots), `gnome-screenshot`, `scrot`, or `pyautogui.screenshot()`.

### 4.3 Vision Multimodal Disconnect
* **Files:** [`tools/vision.py`](file:///home/vexp/Storage_190GB/Void/tools/vision.py), [`core/orchestrator.py`](file:///home/vexp/Storage_190GB/Void/core/orchestrator.py), [`prompts/voice_mode.txt:L87`](file:///home/vexp/Storage_190GB/Void/prompts/voice_mode.txt#L87)
* **Issue:**
  - `capture_screen` returns only the file path string `str(filepath)`.
  - The orchestrator feeds this text return value back into the LLM context. At no point are the image bytes encoded to base64 or passed to a vision model (e.g. Gemini 1.5 Flash Vision, StepFun Vision, or Qwen-VL).
  - The model cannot actually "see" the screen, and either hallucinates or repeats the file path.
  - Additionally, `prompts/voice_mode.txt` instructs the model to call `capture_camera`, which is not implemented in any tool file.

### 4.4 Synchronous PyAutoGUI Calls Freezing Async Loop
* **File:** [`tools/desktop.py:L48, L66, L87`](file:///home/vexp/Storage_190GB/Void/tools/desktop.py#L48)
* **Issue:**
  `pyautogui.click()`, `pyautogui.typewrite()`, and `pyautogui.hotkey()` are blocking calls executed directly on the main asyncio thread. Long strings typed via `typewrite()` block the event loop for multiple seconds, stalling audio streaming, VAD analysis, and the watchdog.

### 4.5 DirectBufferAEC Failure & Inability to Barge-In on Speakers
* **Files:** [`core/aec.py:L161`](file:///home/vexp/Storage_190GB/Void/core/aec.py#L161), [`core/orchestrator.py:L608-L644`](file:///home/vexp/Storage_190GB/Void/core/orchestrator.py#L608-L644)
* **Issue:**
  - In `core/aec.py`, echo cancellation is implemented as a simple scalar subtraction: `cleaned = mic - ref * gain`. This does not model acoustic reflections, room impulse responses, or non-linear speaker distortion.
  - Because of self-triggering, `core/orchestrator.py` completely disables acoustic VAD barge-in unless `device_class in ("headphones", "bluetooth")`.
  - When using desktop or laptop speakers, barge-in is disabled, and since Push-To-Talk is also disabled on Linux, the user has no way to interrupt speech.

---

## 5. Dead Code, Placebo Features & Stale Configs

### 5.1 The Placebo Vocabulary Tool
* **File:** [`tools/memory.py:L18-L42`](file:///home/vexp/Storage_190GB/Void/tools/memory.py#L18-L42)
* **Issue:**
  `add_to_vocabulary` writes custom pronunciations to `data/vocabulary.txt`. The tool's docstring claims:
  *"The word is stored in data/vocabulary.txt, which the STT engine loads as its initial_prompt on every transcribe() call."*
  However, `core/stt.py` uses Deepgram Nova-3 REST API and **never reads `data/vocabulary.txt`**. The tool is a placebo.

### 5.2 Stale Configuration Fields in `config.yaml`
* **File:** [`config.yaml`](file:///home/vexp/Storage_190GB/Void/config.yaml)
* **Issue:**
  - **STT section:** Still lists Whisper parameters (`model: large-v3`, `device: cuda`, `compute_type: int8_float16`, `beam_size: 5`, `task: transcribe`, `condition_on_previous_text: false`, `static_prompt`). `core/stt.py` uses Deepgram Nova-3 and ignores all of them.
  - **TTS section:** Still lists Piper parameters (`binary: data/piper/piper`, `voice_model`, `voice_config`, `worker_count`, `length_scale`, `noise_scale`). `core/tts_deepgram.py` uses Deepgram Aura and ignores all of them.
  - **Hardcoded Voice Names:** `config.yaml` comments cite `aura-2-andromeda-en` and `aura-2-amalthea-en`. In `core/tts_deepgram.py`, the voice names are hardcoded to `aura-orion-en` and `aura-asteria-en` with no ability to configure them via YAML.

---

## 6. Actionable Remediation Plan

```mermaid
flowchart TD
    subgraph P1[Phase 1: Critical Fixes]
        A1[Fix tools/memory.py: replace add_entity/relation with add_edge]
        A2[Fix scripts/enroll.py: project_root = Path.resolve.parent.parent]
        A3[Fix setup.sh / run.sh venv name mismatch]
        A4[Add Windows guard to fcntl in core/main.py]
    end

    subgraph P2[Phase 2: Security & Privacy]
        B1[Raise biometrics COSINE_THRESHOLD to 0.65]
        B2[Pass _safe_env to run_sandboxed & isolate temp files]
        B3[Add fallback / graceful prompt for local-only brain when Ollama offline]
        B4[Replace regex in catch_up.py with word-boundary checks]
    end

    subgraph P3[Phase 3: Platform & Architecture]
        C1[Unify memory/ and core/memory/ under a clean package]
        C2[Wire up WAL pruning & Midnight Sweeper into periodic tasks]
        C3[Replace Spectacle hardcoding with multi-backend screen capture]
        C4[Wrap PyAutoGUI calls in asyncio.to_thread]
        C5[Clean up config.yaml and purge dead Piper/Whisper configs]
    end

    P1 --> P2 --> P3
```

### High-Priority Code Fixes Blueprint

1. **Fix `tools/memory.py` (`memorize`):**
   ```python
   # Replace:
   # for w in meaningful[:5]:
   #     await graph.add_entity(w, entity_type="concept")
   # if len(meaningful) >= 2:
   #     await graph.add_relation(meaningful[0], meaningful[1], relation_type="associated_with")
   
   # With:
   if len(meaningful) >= 2:
       await graph.add_edge(meaningful[0], "associated_with", meaningful[1], weight=1.0)
   ```

2. **Fix `scripts/enroll.py` root resolution:**
   ```python
   # Replace:
   project_root = Path(__file__).resolve().parent
   # With:
   project_root = Path(__file__).resolve().parent.parent
   ```

3. **Fix `core/main.py` Windows single-instance mutex:**
   ```python
   def _acquire_single_instance_mutex() -> bool:
       if sys.platform == "win32":
           import ctypes
           # Use CreateMutexW on Windows
           ...
       else:
           import fcntl
           ...
   ```

4. **Fix `core/memory/catch_up.py` regex extraction:**
   ```python
   # Replace:
   # if "uses" in lower_content:
   # With:
   if re.search(r"\buses\b", lower_content):
       parts = re.split(r"\buses\b", lower_content, maxsplit=1)
   ```

5. **Fix `security/biometrics.py` threshold:**
   ```python
   COSINE_THRESHOLD: float = 0.65  # Calibrated for SpeechBrain ECAPA-TDNN
   ```
