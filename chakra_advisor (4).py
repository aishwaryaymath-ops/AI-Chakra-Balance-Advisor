"""
AI Chakra Balance Advisor
--------------------------
An NLP-based tool that takes a free-text description of a life problem
and suggests which chakra (per traditional chakra philosophy) may be
linked to it, using GPU-accelerated zero-shot text classification.

Course reference: Presidency School of AI and Advanced Studies
Summer Internship Program - 2026 (Day 6/7 - Transformers & LLM techniques)

IMPORTANT: This is a wellness / mindfulness reflection tool inspired by
traditional chakra philosophy. It is NOT a medical or psychological
diagnostic tool and should not be used as a substitute for professional
advice.
"""

import time
import torch
from transformers import pipeline

# ---------------------------------------------------------------------
# 1. Chakra knowledge base
# ---------------------------------------------------------------------
# Each chakra is described with enough context for the zero-shot model
# to match free-text problems to the right category.

CHAKRA_LABELS = [
    "Root chakra - security, safety, financial stability, survival fears",
    "Sacral chakra - creativity, relationships, intimacy, emotional flow, guilt",
    "Solar Plexus chakra - self-confidence, willpower, control, self-doubt",
    "Heart chakra - love, trust, grief, connection, jealousy, isolation",
    "Throat chakra - communication, self-expression, speaking up, honesty",
    "Third Eye chakra - clarity, intuition, focus, confusion, overthinking",
    "Crown chakra - life purpose, spirituality, sense of meaning, connection to something bigger",
]

# Short display name -> (color, breathing tip, affirmation)
CHAKRA_INFO = {
    "Root":         {"color": "Red",    "tip": "Try grounding breathing: inhale 4s, hold 4s, exhale 4s while standing barefoot.",
                      "affirmation": "I am safe, secure, and supported."},
    "Sacral":       {"color": "Orange", "tip": "Try gentle hip-opening stretches with slow belly breathing.",
                      "affirmation": "I allow myself to feel and to create freely."},
    "Solar Plexus": {"color": "Yellow", "tip": "Try 'fire breath': quick sharp exhales through the nose for 20 seconds.",
                      "affirmation": "I am confident and in control of my choices."},
    "Heart":        {"color": "Green",  "tip": "Try placing a hand on your chest and taking 5 slow deep breaths.",
                      "affirmation": "I give and receive love freely."},
    "Throat":       {"color": "Blue",   "tip": "Try humming or gentle chanting for 30 seconds to release throat tension.",
                      "affirmation": "I speak my truth clearly and calmly."},
    "Third Eye":    {"color": "Indigo", "tip": "Try 60 seconds of eyes-closed silence, focusing only on your breath.",
                      "affirmation": "I trust my inner wisdom and see clearly."},
    "Crown":        {"color": "Violet", "tip": "Try 2 minutes of silent meditation with no specific goal.",
                      "affirmation": "I am connected to a greater sense of purpose."},
}


def short_name(label: str) -> str:
    """Extract 'Root', 'Heart', etc. from the full label string."""
    return label.split(" chakra")[0]


# ---------------------------------------------------------------------
# 2. Load the model (GPU accelerated)
# ---------------------------------------------------------------------
def load_classifier(device: int):
    """
    device = 0  -> first GPU (CUDA)
    device = -1 -> CPU
    """
    return pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
        device=device,
    )


# ---------------------------------------------------------------------
# 3. Core inference function
# ---------------------------------------------------------------------
def find_chakra(classifier, user_input: str):
    result = classifier(user_input, CHAKRA_LABELS)
    top_label = result["labels"][0]
    top_score = result["scores"][0]
    return short_name(top_label), top_score, result


def get_advice(chakra_name: str):
    return CHAKRA_INFO[chakra_name]


# ---------------------------------------------------------------------
# 4. GPU vs CPU benchmark (for the report / demo)
# ---------------------------------------------------------------------
def benchmark(sample_text: str, n_runs: int = 5):
    print("\n=== GPU vs CPU Benchmark ===")
    results = {}

    if torch.cuda.is_available():
        gpu_clf = load_classifier(device=0)
        start = time.time()
        for _ in range(n_runs):
            gpu_clf(sample_text, CHAKRA_LABELS)
        gpu_time = (time.time() - start) / n_runs
        results["GPU"] = gpu_time
        print(f"GPU average inference time: {gpu_time:.3f} sec")
    else:
        print("No CUDA GPU detected - skipping GPU benchmark.")

    cpu_clf = load_classifier(device=-1)
    start = time.time()
    for _ in range(n_runs):
        cpu_clf(sample_text, CHAKRA_LABELS)
    cpu_time = (time.time() - start) / n_runs
    results["CPU"] = cpu_time
    print(f"CPU average inference time: {cpu_time:.3f} sec")

    if "GPU" in results:
        speedup = results["CPU"] / results["GPU"]
        print(f"GPU speedup: {speedup:.2f}x faster than CPU")

    return results


# ---------------------------------------------------------------------
# 5. Command-line demo
# ---------------------------------------------------------------------
if __name__ == "__main__":
    device = 0 if torch.cuda.is_available() else -1
    print(f"Loading model on {'GPU' if device == 0 else 'CPU'} ...")
    classifier = load_classifier(device)

    print("\n--- AI Chakra Balance Advisor ---")
    print("Type a life problem you're experiencing (or 'quit' to exit,")
    print("'benchmark' to run the GPU vs CPU speed test).\n")

    while True:
        user_input = input("Describe what's going on: ").strip()
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "benchmark":
            benchmark(user_input if len(user_input) > 5 else
                      "I feel anxious about money and can't focus at work")
            continue

        chakra, score, _ = find_chakra(classifier, user_input)
        advice = get_advice(chakra)

        print(f"\nSuggested chakra to balance: {chakra} Chakra "
              f"(confidence: {score * 100:.1f}%)")
        print(f"Associated color: {advice['color']}")
        print(f"Suggestion: {advice['tip']}")
        print(f"Affirmation: \"{advice['affirmation']}\"\n")
