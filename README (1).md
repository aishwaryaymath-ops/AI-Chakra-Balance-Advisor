# AI Chakra Balance Advisor 🧘

A GPU-accelerated NLP tool that reads a free-text description of a life problem and suggests which chakra — per traditional chakra philosophy — may need balancing, along with a breathing tip and affirmation.

**Capstone Project — Presidency School of AI and Advanced Studies, Presidency University**
Summer Internship Program 2026 | Track: NLP / GPU Systems Optimization | GPU: NVIDIA H200

---

## Architecture

![Architecture Diagram](architecture_diagram.png)

**Pipeline:** User input → GPU-accelerated transformer (zero-shot classification) → chakra match + confidence score → advice lookup table → output.

---

## Features

- Zero-shot text classification using a pretrained transformer (`facebook/bart-large-mnli`) — no training data required
- Runs on GPU (CUDA) with automatic CPU fallback if no GPU is available
- Two interfaces: command-line script and a Streamlit web app
- Built-in GPU vs CPU benchmarking utility
- Google Colab notebook included for GPU-free local setup

---

## Repository Structure

```
├── chakra_advisor.py              # Core logic + CLI demo + GPU/CPU benchmark
├── app.py                         # Streamlit web app interface
├── AI_Chakra_Balance_Advisor.ipynb  # Ready-to-run Google Colab notebook
├── requirements.txt                # Python dependencies
├── architecture_diagram.png        # System architecture diagram
├── make_diagram.py                 # Script that generates the architecture diagram
├── SAMPLE_OUTPUTS.md               # Example runs + benchmark results
├── AI_Chakra_Balance_Advisor_Report.docx  # Formal technical architecture report
├── LICENSE
└── README.md
```

---

## Setup (local machine)

```bash
git clone <your-repo-url>
cd chakra-balance-advisor
pip install -r requirements.txt
```

## Run — command line

```bash
python chakra_advisor.py
```
Type a sentence describing a problem, e.g. *"I've been anxious about money and can't focus at work"*.
Type `benchmark` to run the GPU vs CPU speed comparison. Type `quit` to exit.

## Run — web app

```bash
streamlit run app.py
```

## Run — Google Colab (no local setup needed)

1. Upload `AI_Chakra_Balance_Advisor.ipynb` to [Google Colab](https://colab.research.google.com)
2. `Runtime → Change runtime type → GPU → Save`
3. Run all cells

---

## How It Works

1. The user's sentence is passed to a pretrained language model (`facebook/bart-large-mnli`) using **zero-shot classification**.
2. The model scores the input against 7 chakra descriptions and returns the closest match with a confidence score.
3. A lookup table returns a colour, breathing tip, and affirmation for that chakra.
4. Inference runs on GPU (`device=0`) for speed; a `benchmark()` function compares GPU vs CPU timing directly.

See [SAMPLE_OUTPUTS.md](SAMPLE_OUTPUTS.md) for example runs and benchmark numbers.

---

## Tech Stack

| Component | Tool |
|---|---|
| Language model | `facebook/bart-large-mnli` (Hugging Face Transformers) |
| Framework | PyTorch (CUDA-enabled) |
| Web interface | Streamlit |
| GPU | NVIDIA H200 |

---

## Disclaimer

This is a wellness/mindfulness reflection tool inspired by traditional chakra philosophy. It is **not** a medical or psychological diagnostic tool and should not replace professional advice.

## License

MIT — see [LICENSE](LICENSE).
