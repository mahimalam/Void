# Codebase Remediation Plan & Master Problem Tracker

This plan provides a structured, issue-by-issue roadmap to systematically resolve all architectural disconnects, runtime showstoppers, security vulnerabilities, and concurrency bottlenecks discovered in the **Void** codebase.

Each issue is tracked with root-cause analysis, exact file citations, proposed fix specifications, and individual checkboxes so we can execute them sequentially without missing any detail.

---

## User Review Required

> [!IMPORTANT]
> **Filesystem Read-Only Mount Requirement:**
> The repository path `/home/vexp/Storage_190GB/Void` is located on `/dev/nvme0n1p3` which is mounted **read-only** (`ro, fuseblk`).
> Before execution can begin, the filesystem must be remounted read-write. Please run the following command in your terminal:
> ```bash
> sudo mount -o remount,rw /mnt/windows
> ```
> *(If Windows was hibernated or fast-startup is enabled, a clean Windows shutdown or `ntfsfix` may be needed).*

> [!WARNING]
> **Identity & Naming Alignment (Void vs J.A.R.V.I.S.):**
> We recommend harmonizing database filenames (`data/jarvis.db` -> `data/void.db` with migration or alias) and tool names (`reboot_jarvis` -> `reboot_system`) to prevent identity confusion between prompts and system tools.

---

## Issue Master Tracker & Proposed Changes

```mermaid
graph TD
    P1[Phase 1: Critical Runtime Crashes] --> P2[Phase 2: Security & Data Integrity]
    P2 --> P3[Phase 3: Architecture & Memory Unification]
    P3 --> P4[Phase 4: Concurrency & Performance]
```

---

### Phase 1: Critical Runtime Crashes & Startup Blockers

- [x] **1.1 Fix `memorize` Tool Crash (`AttributeError`)**
  - **Location:** [`tools/memory.py:203-214`](file:///home/vexp/Void/tools/memory.py#L203-L214)
  - **Problem:** `memorize` calls `graph.add_entity()` and `graph.add_relation()`, neither of which exist on `KnowledgeGraph` (only `add_edge(source, relation, target, weight=1.0)` exists). Any attempt by the LLM to store a memory crashes with an `AttributeError`.
  - **Fix:** Update `tools/memory.py` to call `graph.add_edge(subject, predicate, object_)`.

- [x] **1.2 Fix Naive Substring Matching in Catch-Up Graph Extraction**
  - **Location:** [`core/memory/catch_up.py:112-120`](file:///home/vexp/Void/core/memory/catch_up.py#L112-L120)
  - **Problem:** Extracts triplets using naive substring checks (`"uses" in lower_content`, `"owns" in lower_content`, `"likes" in lower_content`) without word boundaries. Words like *"causes"*, *"confuses"*, *"houses"*, or *"towns"* corrupt the graph with nonsense edges (e.g. `'the bug ca'` ➔ `uses` ➔ `' crashes'`).
  - **Fix:** Replace naive `in` checks with regex word boundaries: `re.search(r'\b(uses|owns|likes|works on|prefers)\b', ...)`.

- [x] **1.3 Fix Windows Boot Crash in Single Instance Mutex**
  - **Location:** [`core/main.py:408`](file:///home/vexp/Void/core/main.py#L408)
  - **Problem:** Unconditional `import fcntl` crashes on Windows systems with `ModuleNotFoundError: No module named 'fcntl'`.
  - **Fix:** Wrap `fcntl` import in a `try...except ImportError` block. Provide Windows single-instance mutex using `msvcrt.locking` or a localhost socket bind fallback.

- [x] **1.4 Fix Directory Resolution in Enrollment Script**
  - **Location:** [`scripts/enroll.py:39`](file:///home/vexp/Void/scripts/enroll.py#L39)
  - **Problem:** `project_root = Path(__file__).resolve().parent` evaluates to `scripts/`. Password hashes and voiceprints are written to `scripts/data/` while the application expects them in the project root `data/`.
  - **Fix:** Change to `project_root = Path(__file__).resolve().parent.parent`.

- [x] **1.5 Harmonize Virtualenv Paths Across Shell Launchers**
  - **Locations:** [`setup.sh:31`](file:///home/vexp/Void/setup.sh#L31), [`run.sh:16`](file:///home/vexp/Void/run.sh#L16)
  - **Problem:** `setup.sh` creates `.venv`, but `run.sh` strictly looks for `.venv-linux` or `.venv-win`. Running `setup.sh` followed by `run.sh` fails immediately.
  - **Fix:** Update `run.sh` to check for `.venv`, `.venv-linux`, and `.venv-win` sequentially.

- [x] **1.6 Fix Audio Test Script Import Error**
  - **Location:** [`scripts/test_audio_output.py:21`](file:///home/vexp/Void/scripts/test_audio_output.py#L21)
  - **Problem:** `from core.tts import PiperWorker` fails test collection with `ImportError` because `PiperWorker` was deleted from `core/tts.py`.
  - **Fix:** Update `scripts/test_audio_output.py` to test the active TTS worker (`DeepgramTTSWorker`) or mock worker.

- [x] **1.7 Fix Live Filesystem Mutation in Unit Test**
  - **Location:** [`tests/test_tools.py:33-47`](file:///home/vexp/Void/tests/test_tools.py#L33-L47)
  - **Problem:** `TestNotesTools::test_save_and_get_note` writes directly to project `data/notes/` instead of using a temporary directory fixture, causing it to fail on read-only filesystems or pollute live user notes.
  - **Fix:** Patch `NOTES_DIR` with pytest `tmp_path` fixture.

---

### Phase 2: Security, Privacy & Multimodal Gaps

- [x] **2.1 Prevent Sandbox API Key & Secret Leakage**
  - **Locations:** [`security/sandbox.py:44`](file:///home/vexp/Void/security/sandbox.py#L44), [`tools/code_exec.py:37`](file:///home/vexp/Void/tools/code_exec.py#L37)
  - **Problem:** `security/sandbox.py` launches `subprocess.Popen` without passing a sanitized environment. The `_safe_env()` function in `tools/code_exec.py` is never passed to `Sandbox.run()`. Executed code can dump all environment variables (`OPENAI_API_KEY`, `DEEPGRAM_API_KEY`, etc.).
  - **Fix:** Wire `_safe_env()` into `sandbox.run(env=...)` and ensure `os.environ` is stripped of sensitive keys before child process execution.

- [x] **2.2 Calibrate Permissive Voice Biometric Cosine Threshold**
  - **Location:** [`security/biometrics.py:32`](file:///home/vexp/Void/security/biometrics.py#L32)
  - **Problem:** `COSINE_THRESHOLD: float = 0.20`. ECAPA-TDNN 192-dim cosine similarity between random speakers is often 0.15 - 0.35. A threshold of 0.20 has an unacceptably high false-accept rate.
  - **Fix:** Raise `COSINE_THRESHOLD` to `0.65` (configurable in `config.yaml`).

- [x] **2.3 Resolve Privacy Guardrail Tool Execution Lockout**
  - **Locations:** [`core/router.py:73`](file:///home/vexp/Void/core/router.py#L73), [`core/llm/client.py:318`](file:///home/vexp/Void/core/llm/client.py#L318)
  - **Problem:** Sensitive queries force local Qwen (`force_local_brain = BrainType.QWEN`). But Qwen is hardcoded with `bypass_tools=True`, meaning Qwen cannot read the user's notes or files when asked sensitive questions like "Read my private note".
  - **Fix:** Allow local Qwen to receive tool definitions when tool execution is required, or provide a secure local tool dispatcher.

- [x] **2.4 Connect Multimodal Vision & Fix Tool Hallucinations**
  - **Locations:** [`tools/vision.py:42`](file:///home/vexp/Void/tools/vision.py#L42), [`prompts/voice_mode.txt:30`](file:///home/vexp/Void/prompts/voice_mode.txt#L30)
  - **Problem:**
    1. `capture_screen` returns only a file path string; screenshot image tokens are never passed to the multimodal LLM context.
    2. `capture_screen` hardcodes KDE `spectacle` without cross-platform fallbacks (e.g. `PIL.ImageGrab`).
    3. `prompts/voice_mode.txt` instructs the model to call `capture_camera()`, which does not exist in the codebase.
  - **Fix:** Add `PIL.ImageGrab` fallback to `capture_screen`, return base64 / multimodal payload format, and remove the hallucinated `capture_camera` tool from system prompt.

---

### Phase 3: Architectural Misplacements & Zombie Processes

- [x] **3.1 Consolidate Fractured Memory Architecture & Fix Zombie Observer**
  - **Locations:** [`memory/compaction.py`](file:///home/vexp/Void/memory/compaction.py), [`memory/observer.py`](file:///home/vexp/Void/memory/observer.py), [`core/memory/`](file:///home/vexp/Void/core/memory/), [`core/memory/wal.py`](file:///home/vexp/Void/core/memory/wal.py)
  - **Problem:**
    - `core/memory/` lacks an `__init__.py`.
    - Memory logic is split between top-level `memory/` and `core/memory/`.
    - `memory/observer.py` wakes up weekly to query `daily_summaries` produced by `memory/compaction.py`. But compaction was replaced by WAL, so daily summaries are never created. The observer permanently logs `observer_skipped_no_data`.
  - **Fix:** Add `core/memory/__init__.py`. Re-anchor `observer.py` to analyze processed WAL turns and knowledge graph entities, and consolidate memory tools into `core/memory/`.

- [x] **3.2 Schedule Unwired Maintenance Routines (Synaptic Decay & WAL Pruning)**
  - **Locations:** [`core/memory/graph.py:168`](file:///home/vexp/Void/core/memory/graph.py#L168), [`core/memory/wal.py:145`](file:///home/vexp/Void/core/memory/wal.py#L145), [`core/main.py`](file:///home/vexp/Void/core/main.py)
  - **Problem:** `KnowledgeGraph.apply_synaptic_decay()` and `MemoryWAL.prune_processed_turns()` are implemented and tested, but never scheduled in the running application loop. WAL tables grow forever and edge weights never decay.
  - **Fix:** Register an asynchronous daily maintenance loop in `core/main.py` that invokes synaptic decay and WAL pruning.

- [x] **3.3 Clean Up Stale Config & Handle Unset TTS Key Gracefully**
  - **Locations:** [`core/main.py:239`](file:///home/vexp/Void/core/main.py#L239), [`config.yaml:12-25`](file:///home/vexp/Void/config.yaml#L12-L25)
  - **Problem:** `core/main.py` logs `Falling back to local Piper TTS` if `DEEPGRAM_API_KEY` is missing, but `PiperWorker` was deleted. `config.yaml` still lists stale Whisper and Piper sections.
  - **Fix:** Remove obsolete Piper/Whisper configs from `config.yaml`. In `core/main.py`, clearly log missing Deepgram credentials and disable voice synthesis gracefully without false logging.

- [x] **3.4 Wire Vocabulary Tool to Deepgram Transcription Keywords**
  - **Locations:** [`tools/memory.py:226`](file:///home/vexp/Void/tools/memory.py#L226), [`core/stt.py:65`](file:///home/vexp/Void/core/stt.py#L65)
  - **Problem:** `add_to_vocabulary` appends terms to `data/vocabulary.txt`, claiming STT dynamically reloads it. Deepgram Nova-3 in `core/stt.py` never reads this file.
  - **Fix:** Update `core/stt.py` to read `data/vocabulary.txt` and populate `LiveOptions(keywords=...)` when starting the Deepgram websocket.

---

### Phase 4: Concurrency & Performance

- [x] **4.1 Prevent PyAutoGUI from Freezing the Asyncio Event Loop**
  - **Location:** [`tools/desktop.py:38-70`](file:///home/vexp/Void/tools/desktop.py#L38-L70)
  - **Problem:** Synchronous PyAutoGUI operations (`pyautogui.typewrite`, `pyautogui.press`, `pyautogui.click`) run on the main asyncio thread. Long keystroke sequences block audio streaming and HUD updates.
  - **Fix:** Wrap all PyAutoGUI calls in `await asyncio.to_thread(...)`.

- [x] **4.2 Structured Teardown to Prevent Abrupt Task Cancellation**
  - **Location:** [`core/event_bus.py:190`](file:///home/vexp/Void/core/event_bus.py#L190)
  - **Problem:** `for task in asyncio.all_tasks(): task.cancel()` cancels all tasks unconditionally, including WebSocket flushing and cleanup handlers mid-operation.
  - **Fix:** Exclude `asyncio.current_task()` and coordinate graceful shutdown via an `asyncio.Event`.

---

## Verification Plan

### Automated Tests
Run pytest with the temporary cache directory after each phase:
```bash
.venv-linux/bin/pytest -o cache_dir=/tmp/pytest_cache -v
```
Specific regression checks:
1. `tests/test_tools.py` (Must pass without live filesystem writes).
2. `tests/test_memory.py` (Verify graph add_edge, decay, and catch-up).
3. `scripts/test_audio_output.py` (Verify clean test execution without import errors).

### Manual & Integration Verification
1. **Tool Invocation Verification:**
   - Execute `memorize` with subject, predicate, object and inspect `data/jarvis.db` edges.
   - Execute `add_to_vocabulary` and verify Deepgram STT options receive the keyword list.
2. **Security & Sandbox Verification:**
   - Run Python code via `code_exec` attempting to read `os.environ["DEEPGRAM_API_KEY"]` and verify it returns `None`.
   - Test voice biometric verification with dissimilar audio and verify it is rejected under the `0.65` threshold.
3. **Shutdown Verification:**
   - Trigger shutdown signal and verify event bus, audio workers, and HUD close gracefully without task cancellation tracebacks.
