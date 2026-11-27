from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
TEMP_FRAMES_DIR = BASE_DIR / "temp_frames"
PROMPTS_DIR = BASE_DIR / "prompts"

for directory in (DATA_DIR, OUTPUTS_DIR, TEMP_FRAMES_DIR, PROMPTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

OLLAMA_BASE_URL = "http://localhost:11434"

# Tuned defaults for HP Victus (RTX 3050 4GB VRAM + 32GB DDR5 RAM)
DEFAULT_VISION_MODEL = "qwen2.5vl:3b"
DEFAULT_REASONING_MODEL = "hermes3:8b"
FALLBACK_REASONING_MODEL = "hermes3:3b"

# Frame extraction & deduplication defaults
SAMPLE_FPS = 0.5               # 1 frame every 2 seconds for lightweight scanning
DIFF_THRESHOLD = 18.0          # Mean pixel difference threshold to detect screen change
MAX_KEYFRAMES = 120            # Safety cap per video to keep local runtime predictable

# Default normalized crop box (x_min, y_min, x_max, y_max) in [0.0, 1.0]
DEFAULT_CROP_BOX = (0.0, 0.05, 0.65, 0.95)
CORRECTIONS_FILE = DATA_DIR / "corrections.jsonl"