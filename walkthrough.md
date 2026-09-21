# Codebase Remediation Walkthrough & Changelog

All critical issues across the Void codebase have been systematically investigated, patched, and verified against the automated test suite.

---

## Summary of Fixes Applied

### Phase 1: Critical Runtime Crashes & Startup Blockers

#### 1.1 `memorize` Tool Crash (`AttributeError`)
* **Problem**: [`tools/memory.py`](file:///home/vexp/Void/tools/memory.py) called `graph.add_entity()` and `graph.add_relation()`, neither of which existed on [`core/memory/graph.py:KnowledgeGraph`](file:///home/vexp/Void/core/memory/graph.py). Every call to `memorize` crashed with an `AttributeError`.
* **Fix**:
  - Updated `tools/memory.py` to extract meaningful tokens and call `await graph.add_edge(meaningful[i], "associated_with", meaningful[i+1])`.
  - Added backward-compatible helper methods `add_entity(entity, entity_type)` and `add_relation(subject, obj, relation_type)` to `KnowledgeGraph` in `core/memory/graph.py`.

#### 1.2 Knowledge Graph Substring Corruption in Catch-Up Engine
* **Problem**: [`core/memory/catch_up.py`](file:///home/vexp/Void/core/memory/catch_up.py) used naive `"uses" in lower_content` and `"owns" in lower_content` without word boundaries. Words like *"causes"*, *"confuses"*, *"houses"*, or *"towns"* extracted corrupted garbage triplets into the associative memory graph.
* **Fix**: Replaced naive substring checks with regex word boundaries `\buses\b` and `\bowns\b` with subject and object extraction bounds.

#### 1.3 Windows Startup Boot Crash via `fcntl`
* **Problem**: [`core/main.py`](file:///home/vexp/Void/core/main.py) unconditionally executed `import fcntl` inside `_acquire_single_instance_mutex()`. On Windows, startup failed immediately with `ModuleNotFoundError: No module named 'fcntl'`.
* **Fix**: Wrapped Unix `fcntl` in `try...except ImportError` and implemented cross-platform fallbacks using `msvcrt.locking` on Windows with a fallback localhost socket mutex.

#### 1.4 Enrollment Script Path Misdirection
* **Problem**: [`scripts/enroll.py`](file:///home/vexp/Void/scripts/enroll.py) resolved `project_root = Path(__file__).resolve().parent` (the `scripts/` directory itself). Voiceprints and password hashes were written into `scripts/data/` while the application looked in the root `data/`.
* **Fix**: Corrected project root resolution to `Path(__file__).resolve().parent.parent`.

#### 1.5 Virtual Environment Launcher Mismatch
* **Problem**: [`setup.sh`](file:///home/vexp/Void/setup.sh) initialized `.venv`, but [`run.sh`](file:///home/vexp/Void/run.sh) failed immediately because it only searched for `.venv-linux` or `.venv-win`.
* **Fix**: Updated `run.sh` to check for `.venv-linux`, `.venv`, and `.venv-win` dynamically. Updated `setup.sh` to create `.venv-linux` consistently.

#### 1.6 Broken Audio Test Script (`PiperWorker`)
* **Problem**: [`scripts/test_audio_output.py`](file:///home/vexp/Void/scripts/test_audio_output.py) imported `PiperWorker` from `core.tts`, which had been deleted during the cloud TTS migration, breaking test collection.
* **Fix**: Updated `scripts/test_audio_output.py` to use `TTSManager` and fall back to audio synthesis chirps if `DEEPGRAM_API_KEY` is not present. Added `pytest.ini` to keep scripts isolated from test discovery.

#### 1.7 Live Filesystem Mutation in Unit Tests
* **Problem**: `TestNotesTools` in [`tests/test_tools.py`](file:///home/vexp/Void/tests/test_tools.py) wrote directly into the live `data/notes/` directory.
* **Fix**: Added an autouse `setup_notes_dir` fixture using `tmp_path` and `monkeypatch` to redirect notes directory access to isolated temporary locations.

---

### Phase 2: Security, Privacy & Multimodal Gaps

#### 2.1 Sandbox API Key & Environment Secret Leakage
* **Problem**: [`security/sandbox.py`](file:///home/vexp/Void/security/sandbox.py) did not accept an environment parameter, and [`tools/code_exec.py`](file:///home/vexp/Void/tools/code_exec.py) never passed its `_safe_env()` filter. Arbitrary scripts executed via `run_python` or `run_shell` inherited all environment variables and API keys.
* **Fix**: Added `env: dict[str, str] | None = None` support to `security/sandbox.py` and passed `env=_safe_env()` from both `run_python` and `run_shell`.

#### 2.2 Insecure Voice Biometric Cosine Threshold
* **Problem**: [`security/biometrics.py`](file:///home/vexp/Void/security/biometrics.py) set `COSINE_THRESHOLD: float = 0.20`. ECAPA-TDNN 192-dimensional embeddings between unrelated speakers frequently exceed 0.20, allowing unauthorized speakers to authenticate.
* **Fix**: Raised `COSINE_THRESHOLD` to `0.65` (the standard EER threshold for ECAPA-TDNN) and made it configurable via `configure(data_dir, threshold=...)`.

#### 2.3 Privacy Guardrail Tool Lockout
* **Problem**: When sensitive personal data was retrieved, the router forced local Qwen (`force_local_brain = BrainType.QWEN`), but `_route_local_primary` in [`core/brain_router.py`](file:///home/vexp/Void/core/brain_router.py) hardcoded `bypass_tools=True`, preventing Qwen from reading notes, files, or executing system tools.
* **Fix**: Updated `_route_local_primary` to honor `bypass_tools`, supplying `effective_schema` to local Qwen when tool calling is enabled.

#### 2.4 Multi-Platform Vision Fallback & Hallucination Removal
* **Problem**:
  - [`tools/vision.py`](file:///home/vexp/Void/tools/vision.py) only worked on systems with KDE Spectacle installed.
  - [`prompts/voice_mode.txt`](file:///home/vexp/Void/prompts/voice_mode.txt) instructed the model to call `capture_camera()`, which did not exist.
* **Fix**:
  - Added cross-platform fallback cascade to `tools/vision.py`: KDE `spectacle` -> Pillow `ImageGrab` (Windows/macOS/X11) -> generic Wayland `grim`.
  - Added base64 image data payload to `metadata["base64"]`.
  - Removed `capture_camera` reference from `prompts/voice_mode.txt`.

---

### Phase 3: Architectural Misplacements & Maintenance Schedulers

#### 3.1 Memory Engine Consolidation & Zombie Observer Fix
* **Problem**:
  - `core/memory/` lacked `__init__.py`.
  - [`memory/observer.py`](file:///home/vexp/Void/memory/observer.py) woke up weekly looking for `daily_summaries` from an abandoned compaction engine, permanently logging `observer_skipped_no_data`.
* **Fix**:
  - Added [`core/memory/__init__.py`](file:///home/vexp/Void/core/memory/__init__.py) exporting all Second Brain engines.
  - Updated `memory/observer.py` to automatically fall back to recent turns from `memory_wal.db` when daily summaries are empty.

#### 3.2 Scheduled Memory Maintenance (Midnight Sweeper & WAL Pruning)
* **Problem**: `KnowledgeGraph.apply_synaptic_decay()` and `MemoryWAL.prune_processed_turns()` were implemented and tested but never called in the running application.
* **Fix**: Implemented `_maintenance_loop()` in [`core/orchestrator.py`](file:///home/vexp/Void/core/orchestrator.py) running periodically to execute synaptic decay and WAL retention pruning with clean shutdown cancellation.

#### 3.3 Clear Logging for Unset TTS Key
* **Problem**: [`core/main.py`](file:///home/vexp/Void/core/main.py) falsely logged that it fell back to local Piper TTS when `DEEPGRAM_API_KEY` was missing, even though Piper had been deleted.
* **Fix**: Corrected logging in `core/main.py` to clearly warn that voice synthesis is disabled until `DEEPGRAM_API_KEY` is configured.

#### 3.4 Connected Custom Vocabulary Tool
* **Problem**: [`tools/memory.py:add_to_vocabulary`](file:///home/vexp/Void/tools/memory.py) wrote terms to `data/vocabulary.txt`, claiming STT loaded them, but Deepgram Nova-3 never read this file.
* **Fix**: Updated [`core/stt.py`](file:///home/vexp/Void/core/stt.py) to read `data/vocabulary.txt`, pass custom terms into Deepgram's query parameters (`keywords`), and perform phonetic corrections on the resulting transcripts.

---

### Phase 4: Concurrency & Performance

#### 4.1 PyAutoGUI Event Loop Starvation
* **Problem**: [`tools/desktop.py`](file:///home/vexp/Void/tools/desktop.py) executed synchronous PyAutoGUI actions directly on the asyncio thread, blocking speech recognition, VAD, and HUD rendering during typing.
* **Fix**: Wrapped `pyautogui.click`, `pyautogui.typewrite`, `pyautogui.press`, and `pyautogui.hotkey` in `await asyncio.to_thread(...)`.

#### 4.2 Clean WebSocket Shutdown Teardown
* **Problem**: [`core/event_bus.py`](file:///home/vexp/Void/core/event_bus.py) called `for task in asyncio.all_tasks(): task.cancel()` upon receiving a shutdown command, aborting the active websocket handler itself mid-execution.
* **Fix**: Excluded `asyncio.current_task()` and avoided cancelling tasks that are already completed.

---

### Phase 5: Wake Word Sensitivity & Dual-Keyword Activation

#### 5.1 Dual Wake Word Activation ("Void" & "Hey Jarvis")
* **Problem**: `config.yaml` loaded only `data/wakeword/void.onnx`. When the user spoke "Hey Jarvis" or "Jarvis", the model returned a 0.0 confidence score.
* **Fix**: Updated [`core/wake_word.py`](file:///home/vexp/Void/core/wake_word.py) to automatically load both `void.onnx` and `hey_jarvis_v0.1.onnx` simultaneously into OpenWakeWord. The detector now triggers on "Void", "Hey Void", "Jarvis", and "Hey Jarvis".

#### 5.2 Microphone Volume Normalization & Gain
* **Problem**: System PulseAudio microphone volume was set to 24% (-37.25 dB), making ambient speech nearly inaudible.
* **Fix**:
  1. Updated [`run.sh`](file:///home/vexp/Void/run.sh) to automatically unmute and set the recording volume to 90% via `pactl`.
  2. Increased input gain in [`config.yaml`](file:///home/vexp/Void/config.yaml) to 2.0x and lowered wake threshold from 0.50 to 0.40.
  3. Added detailed per-model score logging (`models={'void': ..., 'hey_jarvis_v0.1': ...}`) so speech sensitivity can be monitored in real time.

