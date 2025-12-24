# Audiobook Generator: GPT-Based Parser Deep Dive

## 1. Repo Map

### Entrypoints

- **`app.py`** - Main Streamlit application entrypoint

  - Triggers: `streamlit run app.py`
  - Handles UI routing, authentication, session management
  - Main tabs: generator, teaser, emotion preview, voice manager, raw parser, history, settings

- **`ui/tabs/raw_parser_tab.py`** - Raw text parser UI tab

  - Invokes `OpenAIParser` for converting raw prose to dialogue format
  - Uses streaming mode (`convert_streaming`) for live progress

- **`audio/batch_generator.py`** - Resumable batch audio generation

  - Uses `DialogueParser` (regex-based) for pre-formatted dialogue
  - Not directly using OpenAI parser (uses formatted input from parser)

- **`run_parser_tests.py`** - Test harness for parser
  - Standalone test runner for `OpenAIParser`

### Main Pipeline Stages

1. **Input** → Raw text (paste/upload) or pre-formatted dialogue
2. **Parsing** → `OpenAIParser.convert()` or `TextParser.parse_to_dialogue_format()`
3. **Voice Assignment** → Character → voice_id mapping via `configs/character_voices.json`
4. **TTS** → ElevenLabs API via `audio/generator.py` and `audio/batch_generator.py`
5. **Audio Assembly** → Concatenation, normalization, crossfading in `batch_generator.py`
6. **Outputs** → MP3 files stored in S3 (`audio_output/` locally, S3 for production)

### Key Directories

- **`parsers/`** - Parser implementations

  - `openai_parser/` - GPT-based parser (primary focus)
  - `dialogue_parser.py` - Regex-based parser for pre-formatted input
  - `text_parser.py` - Analysis and basic parsing utilities

- **`parsers/openai_parser/`** - GPT parser core

  - `openai_parser.py` - Main `OpenAIParser` class
  - `convert_batch.py` - Batch processing with fallback
  - `convert_streaming.py` - Streaming mode for UI
  - `chunker.py` - Token-aware text chunking with overlap
  - `prompt_builder.py` - System/user prompt construction
  - `validator.py` - Post-processing validation and fixing
  - `emotion_utils.py` - Emotion normalization and memory
  - `fallback/` - Fallback parser using Friendli API
  - `core_types.py` - Data structures (RawParseResult, ParserState, DialogueLine)

- **`configs/`** - Configuration files

  - `character_voices.json` - Character → voice_id mappings
  - `emotion_tags.json` - Emotion taxonomy
  - `verb_to_emotion.json` - Speech verb → emotion mapping
  - `adverb_to_emotion.json` - Adverb → emotion mapping
  - `speech_verbs.json` - Recognized speech verbs

- **`audio/`** - TTS and audio processing

  - `generator.py` - Single dialogue sequence generation
  - `batch_generator.py` - Resumable batch processing
  - `voice_manager.py` - Voice configuration management

- **`utils/`** - Utilities

  - `chunking.py` - Simple character-based chunking (for audio generation)
  - `text_normalizer.py` - Text normalization for comparison
  - `session_logger.py` - Session logging infrastructure
  - `s3_utils.py` - S3 storage operations

- **`logs/`** - Diagnostic logs
  - `parser_runs/` - Full parser execution logs
  - `raw_chunks/` - Raw chunk outputs for debugging
  - `examples/` - Example diagnostic outputs (JSONL)

### Config Files

- **`.env`** (not in repo, loaded via `settings.py`)

  - `OPENAI_API_KEY` - OpenAI API key
  - `FRIENDLI_TOKEN` - Friendli fallback API key
  - `ELEVENLABS_API_KEY` - ElevenLabs TTS API key
  - `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_S3_BUCKET` - S3 storage
  - `APP_PASSWORD_CLIENT`, `APP_PASSWORD_TEAM` - App authentication
  - `PARSER_EMOTIONS_MODE` - "strict_list" or "freeform_map"

- **`settings.py`** - Centralized environment variable loading

  - Robust `.env` discovery (explicit path, auto-discovery, fallbacks)
  - FFmpeg path configuration (Windows bundled, Linux system)

- **`config_loader.py`** - Loads JSON configs from `configs/` directory

### External Services

- **OpenAI** (`openai` package, v1.106.1)

  - Model: `gpt-5-mini` (default, configurable)
  - API: `client.responses.create()` (custom endpoint)
  - Keys: Loaded from `OPENAI_API_KEY` in `settings.py`
  - Failure handling: Retry with exponential backoff (3 attempts, 1-8s wait) via `tenacity`
  - Location: `parsers/openai_parser/openai_client.py`

- **Friendli** (fallback parser)

  - Model: `Qwen/Qwen3-235B-A22B-Thinking-2507`
  - API: `client.chat.completions.create()` via `base_url="https://api.friendli.ai/serverless/v1"`
  - Keys: `FRIENDLI_TOKEN` from `.env`
  - Failure handling: Exceptions logged, fallback segments skipped
  - Location: `parsers/openai_parser/fallback/client.py`

- **ElevenLabs** (TTS)

  - Model: `eleven_v3` (default)
  - API: `elevenlabs` package
  - Keys: `ELEVENLABS_API_KEY` from `.env`
  - Failure handling: Retry logic in `audio/batch_generator.py`

- **AWS S3** (storage)
  - Keys: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_S3_BUCKET`
  - Operations: Upload/download via `utils/s3_utils.py`
  - Failure handling: Exceptions caught, fallback to local storage

## 2. Build/Run Understanding

### Standard Dev Commands

No `package.json` or `Makefile` found. This is a Python project:

- **Run locally**: `streamlit run app.py`
- **Dependencies**: `pip install -r requirements.txt`
- **Test parser**: `python run_parser_tests.py` or `python tests/test_raw_parser.py`

### Minimal Steps to Run Locally

1. Install dependencies: `pip install -r requirements.txt`
2. Create `.env` file in project root with:
   - `OPENAI_API_KEY=...`
   - `FRIENDLI_TOKEN=...` (optional, for fallback)
   - `ELEVENLABS_API_KEY=...`
   - `AWS_ACCESS_KEY_ID=...`, `AWS_SECRET_ACCESS_KEY=...`, `AWS_S3_BUCKET=...` (optional)
   - `APP_PASSWORD_CLIENT=...` (for app authentication)
3. Run: `streamlit run app.py`
4. Access: http://localhost:8501

### Broken/Stale/Unused

- **`parsers/openai_parser/parser_logs.txt`** - Appears to be a log file (not code)
- **`packages.txt`** - Unclear purpose (not standard Python dependency file)
- **`runtime.txt`** - Possibly for deployment platform (Heroku-style)
- **`parser/parser_core/`** - Empty `__pycache__` only, likely unused
- **`nltk_data/`** - NLTK data directory, but no clear usage in codebase
- **Legacy code paths**: `legacy_base_parser` flag in `OpenAIParser` suggests old deduplication logic still present

## 3. Parser Deep Dive

### Where is the parser implemented and invoked?

**Implementation**: `parsers/openai_parser/openai_parser.py` (class `OpenAIParser`)

**Invocation points**:

1. **`ui/tabs/raw_parser_tab.py:131`** - Main UI entry point

   ```python
   parser = OpenAIParser(include_narration=include_narration)
   result = parser.convert_streaming(raw_text)  # or parser.convert(raw_text)
   ```

2. **`app.py:7`** - Imported but not directly used in main flow (likely for future use)

3. **`run_parser_tests.py`** - Test harness

**Pipeline integration**: The parser is invoked from the "Raw Parser" tab in the UI. Users paste raw prose, and the parser converts it to formatted dialogue that can then be sent to the main generator.

### Input Contract

**Input**: Raw text string (prose, dialogue, mixed narration)

**Supported formats**:

- Quoted dialogue: `"Hello," said Character.`
- Pre-quote attribution: `Character said, "Hello."`
- Post-quote attribution: `"Hello," he whispered.`
- Narrative prose: `The door opened. He looked around.`
- Mixed: `"I'm here," she said. The room was dark.`

**Preprocessing**:

- Text normalization via `utils/text_normalizer.py` (whitespace, quotes)
- No EPUB/PDF extraction in parser itself (handled by `utils/file_extractor.py` for uploads)

### Output Schema

**Format**: `RawParseResult` dataclass (`parsers/openai_parser/core_types.py:70-76`)

```python
@dataclass
class RawParseResult:
    formatted_text: str  # Human-readable format: "[Character] (emotion1)(emotion2): text"
    dialogues: List[Dict]  # Structured dialogue objects
    stats: Dict[str, int]  # Statistics (quotes_found, lines_emitted, narration_blocks)
    ambiguities: List[Dict]  # Ambiguous attributions with candidates
    warnings: List[str]  # Non-fatal issues
    errors: List[str]  # Fatal errors
```

**Dialogue object schema**:

```json
{
  "character": "CharacterName" | "Narrator" | "Ambiguous",
  "emotions": ["emotion1", "emotion2"],  // Exactly 2 strings
  "text": "The dialogue or narration text",
  "candidates": ["Char1", "Char2"],  // Optional, only when character == "Ambiguous"
  "_src": "ai" | "fb" | "reinj",  // Source: OpenAI, Friendli fallback, or reinjected
  "_sid": "sentence_id_hash",  // Optional sentence ID for tracking
  "_span_start": 0  // Optional position hint for reinjection
}
```

**Example output**:

```json
{
  "formatted_text": "[Brad] (angry)(tense): Get up!\n[Narrator] (soft)(sad): The sun was setting.\n[Ambiguous] (curious)(soft): You two should keep quiet.",
  "dialogues": [
    { "character": "Brad", "emotions": ["angry", "tense"], "text": "Get up!" },
    {
      "character": "Narrator",
      "emotions": ["soft", "sad"],
      "text": "The sun was setting."
    },
    {
      "character": "Ambiguous",
      "emotions": ["curious", "soft"],
      "candidates": ["Aria", "Luca"],
      "text": "You two should keep quiet."
    }
  ],
  "stats": { "quotes_found": 3, "lines_emitted": 3, "narration_blocks": 1 },
  "ambiguities": [
    {
      "id": "amb-1-12345",
      "text": "You two should keep quiet.",
      "candidates": ["Aria", "Luca"]
    }
  ],
  "warnings": [],
  "errors": []
}
```

### Chunking Strategy

**Location**: `parsers/openai_parser/chunker.py:99-174` (`build_chunks`)

**Algorithm**:

1. **Token-aware chunking** using `tiktoken` (cl100k_base encoding, fallback to char/4 heuristic)
2. **Paragraph-first**: Split by `\n{2,}` (double newlines)
3. **Sentence-level**: Within paragraphs, split by sentence boundaries (`.!?` optionally followed by closing quotes, ellipses, em-dash)
4. **Sliding window overlap**: Last 2 sentences of each chunk are repeated at the start of the next chunk (configurable `overlap_sentences=2`)
5. **Token budget**: Default `max_tokens=3000` per chunk (configurable via `parser.max_tokens_per_chunk`)

**Boundary handling**:

- Respects paragraph boundaries (prefers flush at 80% of token budget)
- Handles oversized sentences (hard split if sentence alone exceeds budget)
- Overlap prevents context loss at chunk boundaries

**Example**:

```
Chunk 1: [sentences 1-10, tokens: 2800]
Chunk 2: [sentences 9-10 (overlap), sentences 11-20, tokens: 2900]
```

### Structure Enforcement

**1. JSON Schema Validation** (`parsers/openai_parser/validator.py:55-226`):

- Uses `pydantic.BaseModel` (`DialogueLine`) for structure validation
- Enforces: `character` (string), `emotions` (list of 2 strings), `text` (string)
- Rejects malformed objects, logs warnings

**2. Prompt Engineering** (`parsers/openai_parser/prompt_builder.py`):

- **System prompt** (`build_system_prompt`): ~100 lines of strict instructions
  - JSONL format requirement
  - Character attribution rules (Narrator vs POV, dialogue attribution)
  - Emotion rules (exactly 2, from allowed set or freeform)
  - Coverage rule: "Do NOT skip or drop any input sentence"
  - Few-shot examples
- **User prompt** (`build_user_prompt`): Chunk text + optional previous chunk summary

**3. Retry Logic** (`parsers/openai_parser/openai_client.py:26-27`):

- `@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))`
- Retries on API failures, not on malformed JSON

**4. Post-processing Validation** (`parsers/openai_parser/validator.py`):

- Character normalization (unknown → "Ambiguous", proper names auto-allowed)
- Emotion enforcement (exactly 2, canonicalization, fallback to defaults)
- Ambiguous → Narrator coercion (heuristic: no quotes + looks like narration)
- Refusal detection (skips AI policy disclaimers)

**5. JSONL Parsing** (`parsers/openai_parser/convert_batch.py:144-201`):

- Tolerant parsing: extracts `{...}` objects from raw output
- Skips non-JSON lines, AI refusal phrases
- Retry with "IMPORTANT: Output JSONL ONLY." if no valid lines found

### Prompts

**System Prompt** (key excerpts from `prompt_builder.py:8-116`):

```
You are a strict audiobook dialogue parser.
Output MUST be JSON Lines (JSONL), one object per line, with EXACT keys: character (string), emotions (array of 2 strings), text (string).

Character attribution rules:
- Infer the speaker ONLY when text clearly attributes it.
- If uncertain about the character → use character 'Ambiguous' and include 2–5 'candidates'.
- Do NOT invent names.
- Narrator vs POV:
  * Use 'Narrator' for objective, third-person description or scene setting that is NOT tied to any specific character's perspective.
  * Use the active POV character only when the line clearly reflects their own perspective (first-person pronouns like 'I', 'me', 'my' AND context showing it's their thought/feeling).
- Dialogue attribution (quoted speech):
  * If quoted text is followed by said/asked/whispered/shouted/replied/murmured + a name or pronoun, infer that subject as the speaker.
  * If a line starts with a name or pronoun and includes quoted text later, infer that subject as the speaker of the quoted dialogue.
  * When both a quote and an attribution verb appear in one sentence, output exactly TWO lines: (1) the quote with the correct speaker, (2) the remaining descriptive clause as Narrator.

Emotion rules:
- Provide exactly TWO emotions per line.
- Use short, simple, lowercase emotions (single words, no hyphens).
- Prefer common TTS-friendly adjectives; avoid rare/flowery terms.
  e.g., calm, soft, tense, angry, sad, happy, excited, fearful, surprised, serious, playful, sarcastic, tender, confident, nervous, warm, cold.

Coverage rule: Do NOT skip or drop any input sentence. Every sentence from the input MUST appear as exactly one JSONL output line.

Known characters so far: [list of up to 50 characters]
State summary: {"recent_characters": [...], "last_speaker": "...", "last_emotions": {...}, "unresolved": [...]}
```

**User Prompt** (`prompt_builder.py:119-125`):

```
[Optional: Previous chunk summary: ...]

Text to parse:
[chunk text]
```

### Model Selection and Parameters

**Model**: `gpt-5-mini` (default, set in `OpenAIParser.__init__:56`)

**API Call** (`parsers/openai_parser/openai_client.py:38-44`):

```python
response = client.responses.create(
    model=model,  # "gpt-5-mini"
    input=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ],
)
```

**Parameters**: No explicit `temperature`, `max_tokens`, or `top_p` set (uses API defaults)

**Model selection**: Hardcoded in constructor, no dynamic selection logic

### Speaker Detection and Normalization

**Detection** (handled by GPT via prompt):

- Name-based: "Character said..." → Character
- Pronoun-based: "he said" → last mentioned male character (GPT infers from context)
- Quote attribution: "..." said Character → Character
- Ambiguous: Unclear attribution → "Ambiguous" with candidates

**Normalization** (`parsers/openai_parser/validator.py:88-125`):

- Unknown characters → "Ambiguous" (unless looks like proper name: TitleCase, 1-3 words, no digits → auto-allowed)
- Proper names auto-added to `state.known_characters`
- Character name sanitization in fallback (`parsers/openai_parser/fallback/parsing.py:325-333`)

**Narrator vs Character**:

- **Narrator**: Objective third-person description, scene setting, not tied to POV
- **Character**: When line reflects character's perspective (first-person pronouns + context) or named character performs action/speaks
- **Coercion** (`validator.py:163-173`): Ambiguous → Narrator if no quotes + looks like narration (third-person pronouns, known character mentions, declarative fragments)

### Quote Handling

**Extraction** (`parsers/openai_parser/fallback/parsing.py:7-38`):

- Handles straight (`"..."`) and curly quotes (`"..."`, `'...'`)
- Normalizes and strips trailing punctuation

**Attribution** (via prompt instructions):

- Post-quote: `"Hello," said Brad.` → `{"character": "Brad", "text": "Hello,"}`
- Pre-quote: `Brad said, "Hello."` → `{"character": "Brad", "text": "Hello."}`
- Mixed: `"Hello," he whispered, brushing her hair.` → Two lines:
  1. `{"character": "Brad", "text": "Hello."}` (quote)
  2. `{"character": "Narrator", "text": "He brushed her hair."}` (action)

**Nested Dialogue**: Not explicitly handled; GPT infers from context

**Italics/Stage Directions**: Not explicitly handled; treated as narration

**Ambiguous Attribution**: Marked as "Ambiguous" with candidates list

### Post-Processing

**1. Validation** (`parsers/openai_parser/validator.py:55-226`):

- Character normalization, emotion enforcement, refusal detection

**2. Emotion Promotion** (`parsers/openai_parser/convert_batch.py:36-87`):

- Scans chunk text for speech verbs near quotes
- Promotes verb-mapped emotion to primary position
- Example: `"Go away!" he shouted.` → `["angry", "tense"]` (shouted → angry)

**3. Deduplication** (`parsers/openai_parser/chunker.py:177-356`):

- **Primary**: Exact hash match (character|text) → drop duplicate
- **Secondary**: Normalized text match across characters → prefer non-Narrator version
- **Cross-speaker conflicts**: Logged, prefer non-Ambiguous over Ambiguous
- **Short guard**: Lines ≤25 chars from fallback/reinject are less aggressively deduplicated

**4. Merging** (`parsers/openai_parser/convert_batch.py:866-881`):

- Consecutive same-character lines merged (text concatenated, emotions deduplicated)

**5. Reinjection** (`parsers/openai_parser/convert_batch.py:884-1094`):

- Detects missing sentences (coverage check)
- Reinjects as Narrator or last speaker (heuristic-based)
- Uses sentence ID (SID) tracking for precise anchoring when available

**6. REJECTED Purge** (`parsers/openai_parser/convert_batch.py:1128-1137`):

- Removes lines marked "REJECTED" by OpenAI (content policy violations)

### Error Handling

**1. API Failures** (`parsers/openai_parser/openai_client.py:26-27`):

- Retry: 3 attempts, exponential backoff (1-8s)
- On final failure: Exception raised, logged to session logger

**2. Malformed JSON** (`parsers/openai_parser/convert_batch.py:144-201`):

- Tolerant parsing: extracts `{...}` objects, skips non-JSON lines
- If no valid lines: Retry with "IMPORTANT: Output JSONL ONLY." prompt addition
- Invalid objects: Skipped, logged as warnings

**3. Timeouts**: Not explicitly handled (relies on OpenAI client timeout)

**4. Partial Results**:

- Missing sentences detected via coverage check → fallback parser invoked
- REJECTED lines → fallback parser invoked for those segments

**5. Fallback Parser Failures** (`parsers/openai_parser/convert_batch.py:711-718`):

- Exceptions caught, logged, segment skipped (continues with remaining segments)

**6. Validation Errors** (`parsers/openai_parser/validator.py:175-180`):

- Pydantic validation errors → line dropped, warning added

### Tests and Fixtures

**Test File**: `tests/test_raw_parser.py`

- Basic attribution tests (post-quote, narration-based, pronoun resolution)
- Multiple character tests
- Punctuation handling
- Emotion/adverb inference
- Complex narration tests

**Test Harness**: `run_parser_tests.py`

- Standalone runner with sample inputs
- Tests both `include_narration=True` and `False` modes

**Example Logs**: `logs/examples/`

- `ambig_to_narrator_examples.jsonl` - Ambiguous → Narrator coercion examples
- `cross_source_merge_examples.jsonl` - Cross-source deduplication examples
- `emo_default_examples.jsonl` - Emotion defaulting examples
- `missing_sid_span_examples.jsonl` - Missing sentence ID tracking examples

**Proposed High-Value Tests** (not currently present):

1. **Long context test**: 10,000+ word input with multiple characters, verify chunking and state propagation
2. **Nested quotes test**: `"He said, 'Hello there.'"` → verify correct attribution
3. **Edge case coverage**: Empty input, only narration, only quotes, mixed punctuation styles

## 4. Current Behavior Verification

### Sample Inputs/Outputs

**Test inputs** (from `tests/test_raw_parser.py`):

- `'"Hi," said Brad. "I'm home," he said.'`
- `'Brad entered. "I'm home," he said.'`
- `'"Hello there."'` (fallback to narrator)

**Example logs** (`logs/examples/`):

- Diagnostic JSONL files showing coercion decisions, merge conflicts, emotion defaults

### Parser Flow Simulation

**Runtime flow** (no external calls simulation possible due to GPT dependency):

1. **Input**: `"Hello," said Brad. The door closed.`
2. **Chunking**: Single chunk (small input) → `[chunk_text]`
3. **Prompt building**: System prompt + user prompt with chunk text
4. **OpenAI call**: `client.responses.create(model="gpt-5-mini", input=[system, user])`
5. **Response parsing**: Extract JSONL lines → `[{"character": "Brad", "emotions": ["calm", "soft"], "text": "Hello,"}, {"character": "Narrator", "emotions": ["soft", "neutral"], "text": "The door closed."}]`
6. **Validation**: Ensure 2 emotions, normalize characters
7. **Coverage check**: Compare input sentences to parsed output → no missing
8. **Deduplication**: No duplicates
9. **Formatting**: `"[Brad] (calm)(soft): Hello,\n[Narrator] (soft)(neutral): The door closed."`

**What to inspect/log**:

- `logs/parser_runs/parser_run_YYYY-MM-DD_HHMMSS.txt` - Full debug log per run
- `logs/raw_chunks/raw_chunk_{idx}_{timestamp}.jsonl` - Raw OpenAI outputs when >50% REJECTED
- Console output: `[DIAG]`, `[VALIDATE]`, `[REINJ]`, `[FB]` prefixed diagnostic messages
- Session logger: `utils/session_logger.py` writes to S3 or local files

### Current Parser Weaknesses (Top 5)

1. **No explicit temperature/parameter control**: Uses API defaults, may be too creative or too conservative
2. **Pronoun resolution ambiguity**: "he said" after multiple males → may incorrectly attribute (relies on GPT context, no explicit tracking)
3. **Nested quotes not explicitly handled**: `"He said, 'Hello.'"` may not split correctly
4. **Reinjection heuristics are brittle**: Missing sentence detection uses token similarity (0.60-0.70 threshold), may miss very short sentences or false-positive on similar but different sentences
5. **Fallback parser model mismatch**: Friendli uses different model (`Qwen/Qwen3-235B-A22B-Thinking-2507`) which may have different behavior than OpenAI, causing inconsistent outputs

## 5. Proposed Improvements

### 1. Reliability/Validation

**Issue**: Malformed JSON handling is tolerant but may miss edge cases; no schema validation before processing.

**Improvement**: Add pre-validation JSON schema check using `jsonschema` library before Pydantic validation. Validate each JSONL line against a strict schema, log schema violations with line numbers, and retry with schema-explicit prompt if >10% of lines fail.

**Location**: `parsers/openai_parser/convert_batch.py:144-201` (`_parse_jsonl`)

**Code sketch**:

```python
import jsonschema

DIALOGUE_SCHEMA = {
    "type": "object",
    "required": ["character", "emotions", "text"],
    "properties": {
        "character": {"type": "string"},
        "emotions": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
        "text": {"type": "string"},
        "candidates": {"type": "array", "items": {"type": "string"}}
    }
}

def _parse_jsonl(raw_output: str) -> List[Dict[str, Any]]:
    # ... existing parsing ...
    for obj in objs:
        try:
            jsonschema.validate(obj, DIALOGUE_SCHEMA)
        except jsonschema.ValidationError as e:
            warnings.append(f"Schema violation: {e.message}")
            continue
```

### 2. Speaker Attribution Quality

**Issue**: Pronoun resolution relies entirely on GPT context; no explicit tracking of "last mentioned male/female" for disambiguation.

**Improvement**: Add explicit pronoun tracking in `ParserState`. When GPT outputs "Ambiguous" with pronoun-based candidates, use state to resolve: track `last_male_mentioned`, `last_female_mentioned`, `last_they_mentioned`. If candidates include pronouns, resolve using state before marking as Ambiguous.

**Location**: `parsers/openai_parser/core_types.py:86-91` (extend `ParserState`), `parsers/openai_parser/validator.py:163-173` (add resolution logic)

**Code sketch**:

```python
@dataclass
class ParserState:
    known_characters: Set[str]
    last_speaker: Optional[str]
    last_male_mentioned: Optional[str]  # NEW
    last_female_mentioned: Optional[str]  # NEW
    last_emotions: Dict[str, List[str]]
    unresolved_ambiguities: List[Dict[str, Any]]

# In validator, before coercion:
if char == "Ambiguous" and it.get("candidates"):
    cands = it.get("candidates", [])
    if "he" in cands and state.last_male_mentioned:
        char = state.last_male_mentioned
    elif "she" in cands and state.last_female_mentioned:
        char = state.last_female_mentioned
```

### 3. Speed/Cost Optimization

**Issue**: No caching of OpenAI responses across runs; chunking may create unnecessary overlap for very long texts.

**Improvement**:

- **Persistent cache**: Use file-based or Redis cache for OpenAI responses (keyed by chunk text hash + state summary). Cache hits skip API calls entirely.
- **Adaptive chunking**: For texts >50k tokens, use larger chunks (5000 tokens) with 3-sentence overlap instead of 3000/2. Reduces API calls by ~40% for long texts.

**Location**: `parsers/openai_parser/openai_parser.py:70` (extend `_cache` to persistent), `parsers/openai_parser/chunker.py:99` (add adaptive logic)

**Code sketch**:

```python
# In OpenAIParser.__init__:
import pickle
CACHE_FILE = Path("logs/parser_cache.pkl")
if CACHE_FILE.exists():
    with open(CACHE_FILE, "rb") as f:
        self._cache = pickle.load(f)
else:
    self._cache = {}

# After API call:
self._cache[cache_key] = raw_output
with open(CACHE_FILE, "wb") as f:
    pickle.dump(self._cache, f)

# In build_chunks:
total_tokens_est = len(enc.encode(text)) if enc else len(text) // 4
if total_tokens_est > 50000:
    max_tokens = 5000
    overlap_sentences = 3
```

### 4. Maintainability

**Issue**: `convert_batch.py` is 1248 lines with mixed concerns (parsing, validation, fallback, reinjection, deduplication). Hard to test and modify.

**Improvement**: Split into focused modules:

- `convert_batch.py` - Orchestration only (calls other modules)
- `post_process.py` - Validation, emotion promotion, merging
- `coverage_check.py` - Missing sentence detection, reinjection logic
- `deduplication.py` - All deduplication logic (move from `chunker.py`)
- Keep `fallback/` as-is (already modular)

**Location**: Refactor `parsers/openai_parser/convert_batch.py` into multiple files

**Structure**:

```
parsers/openai_parser/
  convert_batch.py  # ~200 lines: orchestration
  post_process.py   # ~300 lines: validation, merging
  coverage_check.py # ~200 lines: missing detection, reinjection
  deduplication.py # ~200 lines: moved from chunker.py
  chunker.py       # ~100 lines: chunking only
```

**Benefits**: Easier unit testing, clearer boundaries, reduced cognitive load when modifying one aspect.

---

## Summary

The GPT-based parser is a sophisticated system with:

- **Token-aware chunking** with sentence-level overlap
- **Strict prompt engineering** for JSONL output
- **Multi-stage validation** (schema, character, emotion)
- **Fallback parser** (Friendli) for missing/rejected segments
- **Reinjection logic** for coverage gaps
- **Deduplication** with cross-speaker conflict handling

**Key strengths**: Robust error handling, comprehensive post-processing, diagnostic logging.

**Key weaknesses**: No explicit parameter control, pronoun resolution ambiguity, large monolithic file, no persistent caching.

The parser successfully converts raw prose to structured dialogue format, with fallback mechanisms ensuring coverage even when OpenAI refuses content or misses sentences.

