Mantap, repository sudah ter-*clone* ke `D:\LEARNING\hermes-psikotest-analyzer`, struktur folder sudah terbuat, dan `.gitignore` sudah siap.

Sekarang kita lanjut ke **tahap pembuatan `README.md` + `requirements.txt` + `config/settings.py**`, lalu menyusul modul inti (`core/` & `app.py`) secara bertahap agar rapi dan mudah Anda *test* di lokal.

---

### Langkah 1: Buat `README.md` (Gaya Dokumentasi Khas Proyek Anda, *Header* Original, Arsitektur, Tech Stack & File Tree)

Simpan konten berikut sebagai `D:\LEARNING\hermes-psikotest-analyzer\README.md`:

```markdown
# Hermes Psikotest Analyzer 🎯⚡

A local, privacy-first **Streamlit** application for self-learning and performance review from online psychotest screen recordings. Upload a full video locally, automatically detect active test/subtest segments, solve questions independently first before comparing with your recorded answers, run a **Review Bot** sanity check (*"All code is SLOP, except mine"*), and save both a **Quick Preview** and a **Full Summary** (`.md` / `.txt`) locally without uploading raw videos to GitHub.

---

## ✨ Key Features

- **100% Local & Privacy-Safe Workflow:** Videos, temporary frames, correction logs, and generated `.md`/`.txt` reports stay on your machine (`outputs/` and `temp_frames/` are ignored in Git).
- **No Manual Pre-Trimming Needed:** Upload full screen recordings directly in Streamlit; the pipeline automatically detects active test/subtest sections, extracts change frames, and crops the question area.
- **Subtest, Question Count & Duration Detection:** Identifies test/subtest titles (when visible), detected question counts, and working duration/timers per section.
- **Solve-First & Answer Comparison:** Solves questions independently before comparing against your selected option in the video, highlighting mismatches, time-pressured items, and visual ambiguities.
- **Review Bot ("Anti-SLOP" Sanity Check):** Audits vision & reasoning outputs for low-confidence/watermarked frames, arithmetic/logic consistency, and answer-comparison accuracy before finalizing the report.
- **Continuous Self-Improvement Loop:** Save manual corrections/notes locally (`data/corrections.jsonl`) so future runs can inject relevant past correction examples into the evaluation prompts.
- **Quick Preview + Full Summary Export:**
  - **Quick Preview:** Fast overview of detected subtests, estimated alignment/accuracy, pacing bottlenecks, and top improvement areas.
  - **Full Summary (`.md` & `.txt`):** Item-by-item breakdown, step-by-step reasoning, more efficient solving strategies, and web study topics/keywords for weak areas.

---

## 🏗️ Project Architecture & Data Flow

```text
Uploaded Full Video (.mp4 / .mkv) [Local Only]
        │
        ▼
[1] Video & Segment Detector (FFmpeg / OpenCV)
        │  ├─ Detect active test/subtest windows & timer/duration
        │  └─ Deduplicate frames & crop question ROI
        ▼
[2] Vision Reader (Ollama Vision: qwen2.5vl)
        │  └─ Read subtest title, question text/visuals, & user choice
        ▼
[3] Independent Solver & Comparator (Ollama: Hermes 3)
        │  ├─ Solve question objectively first (using past corrections if relevant)
        │  └─ Compare with video selection & diagnose approach/time gaps
        ▼
[4] Review Bot ("Anti-SLOP" Sanity Gate)
        │  └─ Flag low-confidence frames, logic mismatches, & manual-check items
        ▼
[5] Report Builder & Local Exporter (.md / .txt)
           ├─ Quick Preview (UI + saved summary)
           └─ Full Summary + Improvement Tips & Web Study Topics

```

---

## 🛠️ Tech Stack

| Component | Technology |
| --- | --- |
| **Frontend / UI** | Streamlit |
| **Backend Language** | Python 3.10+ |
| **Video & Frame Processing** | FFmpeg, OpenCV (`opencv-python`), Pillow (`Pillow`), NumPy |
| **Vision Model (OCR & Visuals)** | Ollama (`qwen2.5vl:3b` default, `qwen2.5vl:7b` optional) |
| **Reasoning, Solver & Evaluator** | Ollama (`hermes3:8b` / `hermes3:3b`) |
| **Report & Data Handling** | Markdown (`.md`), Plain Text (`.txt`), JSONL |

---

## 📁 Project Structure

```text
hermes-psikotest-analyzer/
├── app.py                          # Main Streamlit application entry point
├── requirements.txt                # Python dependencies
├── .gitignore                      # Ignores videos, temp frames, venv, outputs
├── LICENSE                         # MIT License
├── README.md                       # Project documentation
├── config/
│   └── settings.py                 # Models, crop defaults, thresholds, paths
├── core/
│   ├── video_processor.py          # Frame extraction, dedup, ROI cropping
│   ├── segment_detector.py         # Subtest/section & timer/duration detection
│   ├── vision_extractor.py         # Vision LLM reader for frames & choices
│   ├── solver_evaluator.py         # Solve-first logic, comparison, gap analysis
│   ├── review_bot.py               # "Anti-SLOP" sanity & confidence reviewer
│   ├── feedback_memory.py          # Local correction log & few-shot retrieval
│   └── report_builder.py           # Quick Preview & Full Summary (.md/.txt)
├── prompts/
│   ├── vision_extract.txt          # Prompt for extracting subtest & question
│   ├── solve_and_compare.txt       # Prompt for solving first & comparing answers
│   ├── review_bot.txt              # Prompt for sanity-checking outputs
│   └── summary_and_refs.txt        # Prompt for weaknesses & study references
├── data/
│   └── corrections.jsonl           # Local user correction history (gitignored)
├── outputs/                        # Generated .md / .txt reports (gitignored)
└── temp_frames/                    # Temporary extracted frames (gitignored)

```

---

## ⚙️ Installation & Setup

### Prerequisites

* **Python 3.10+**
* **FFmpeg** installed and available in system `PATH`
* **Ollama** installed locally ([ollama.com](https://ollama.com))

### Step 1: Clone via SSH

```bash
git clone git@github.com:faisalri/hermes-psikotest-analyzer.git
cd hermes-psikotest-analyzer

```

### Step 2: Virtual Environment & Dependencies

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
# or .venv\Scripts\Activate.ps1  # Windows PowerShell

pip install -r requirements.txt

```

### Step 3: Pull Ollama Models (Tuned for 4 GB VRAM + 32 GB RAM)

```bash
ollama pull qwen2.5vl:3b
ollama pull hermes3:8b
# Optional lighter reasoning model:
# ollama pull hermes3:3b

```

---

## 🚀 How to Run

1. Ensure the **Ollama** service is running (`ollama serve` if needed).
2. Start the Streamlit app:
```bash
streamlit run app.py

```


3. Open `http://localhost:8501`, upload your local psychotest video, review the **Quick Preview**, inspect the **Full Summary** + **Review Bot** notes, and save/download `.md` or `.txt` files to `outputs/`.

---

## ⚠️ Disclaimer & Scope

* **Self-Learning Only:** This tool is built for personal study, pattern reflection, and workflow evaluation—not for official psychometric scoring, IQ assessment, or HR evaluation.
* **Visual & Watermark Caveat:** Small visual details, dense patterns, or screen watermarks may limit OCR/vision certainty; such items are flagged by the **Review Bot** for manual eye-check.

```