import re
from answer_templates import ANSWER_TEMPLATES

try:
    from langchain_ollama import OllamaLLM as Ollama
except ImportError:
    from langchain_community.llms.ollama import Ollama


def clean_text(text):
    """Remove noise and extra formatting."""
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"Answer\s*[:\-]?", "", text, flags=re.IGNORECASE)
    return text.strip()


def generate_answer(question_type: str, question: str, context: str) -> str:
    """
    Generate the correct answer using local Ollama Mistral.
    - Uses 'mistral' model installed via Ollama.
    - Works offline.
    - Enforces single-letter output for MCQs.
    """
    if question_type not in ANSWER_TEMPLATES:
        question_type = "short_answer"

    # Construct the LLM prompt
    prompt = ANSWER_TEMPLATES[question_type].format(
        question=question,
        context=context
    )

    # Create local model instance
    model = Ollama(model="mistral", temperature=0.2, timeout=45)

    # Get model output
    response = model.invoke(prompt)
    if not response:
        return "No response generated."

    result = response.strip()

    # --- OBJECTIVE SECTION (MCQ) ---
    if question_type == "objective":
        # 1️⃣ Extract the single correct option (A/B/C/D)
        match = re.search(r"(?i)(?:^|\b)(?:answer|option)?\s*[:\-]?\s*([ABCD])\b(?![a-z])", result)
        answer = match.group(1).upper() if match else "N/A"

        # 2️⃣ Fallback sanity check
        if answer not in ["A", "B", "C", "D"]:
            print(f"[WARN] Invalid MCQ answer detected: {result}")
            answer = "N/A"

        return f"{answer})" if answer != "N/A" else "N/A"

    # --- VERY SHORT ANSWER ---
    elif question_type == "very_short_answer":
        # Expect a single, factual line
        cleaned = result.split("\n")[0].strip()
        return clean_text(cleaned)

    # --- SHORT ANSWER ---
    elif question_type == "short_answer":
        # Expect 2–3 concise lines
        cleaned = "\n".join(result.splitlines()[:3]).strip()
        return clean_text(cleaned)

    # --- LONG ANSWER ---
    elif question_type == "long_answer":
        # Expect 4–5 sentences maximum
        cleaned = "\n".join(result.splitlines()[:5]).strip()
        return clean_text(cleaned)

    # --- CASE STUDY ---
    elif question_type == "case_study":
        # Label subparts if missing
        lines = [l.strip() for l in result.splitlines() if l.strip()]
        formatted = []
        for i, line in enumerate(lines):
            if not re.match(r'^\([abc]\)', line, re.I):
                line = f"({chr(97 + i)}) {line}"  # add (a), (b), (c)
            formatted.append(line)
        return "\n".join(formatted)

    # --- FALLBACK ---
    else:
        return clean_text(result)

'''import re
from answer_templates import ANSWER_TEMPLATES
import torch

try:
    from langchain_ollama import OllamaLLM as Ollama
except ImportError:
    from langchain_community.llms.ollama import Ollama


  
def clean_text(text):
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"Answer\s*[:\-]?", "", text, flags=re.IGNORECASE)
    return text.strip()


def generate_answer(question_type: str, question: str, context: str) -> str:
    """
    Generate the correct answer using local Ollama Mistral.
    - Uses 'mistral' model installed via Ollama.
    - Works fully offline on your system.
    - Handles different answer logic for MCQ vs. descriptive types.
    """
    if question_type not in ANSWER_TEMPLATES:
        question_type = "short_answer"

    # Build the prompt from templates (defined elsewhere)
    prompt = ANSWER_TEMPLATES[question_type].format(
        question=question,
        context=context
    )

    # Create Ollama instance (connects to localhost:11434)
    model = Ollama(model="mistral", temperature=0.2, timeout=45)

    # Generate model response
    response = model.invoke(prompt)
    if not response:
        return "No response generated."

    result = response.strip()

    # --- Separate logic per section type ---
    if question_type == "objective":
        # Extract only option letter (A/B/C/D), ignore explanation
        match = re.search(r"(?i)(?:^|\b)Answer\s*[:\-]?\s*([ABCD])\b", result)
        if not match:
            match = re.search(r"(?i)\b([ABCD])\b(?=\)|\s|$)", result)

        answer = match.group(1).upper() if match else "A"  # fallback
        return f"{answer})"  # return properly formatted option letter

    elif question_type == "very_short_answer":
        # Expect a 1-line factual answer
        cleaned = result.split("\n")[0].strip()
        return clean_text(cleaned)

    elif question_type == "short_answer":
        # Expect 2–3 line conceptual explanation
        cleaned = "\n".join(result.splitlines()[:3]).strip()
        return clean_text(cleaned)

    elif question_type == "long_answer":
        # Expect 4–5 line descriptive answer
        cleaned = "\n".join(result.splitlines()[:5]).strip()
        return clean_text(cleaned)

    elif question_type == "case_study":
        # Handle multiple subparts (a), (b), (c)
        lines = [l.strip() for l in result.splitlines() if l.strip()]
        formatted = []
        for i, line in enumerate(lines):
            if not re.match(r'^\([abc]\)', line, re.I):
                line = f"({chr(97 + i)}) {line}"  # label missing subparts
            formatted.append(line)
        return "\n".join(formatted)

    else:
        # Fallback (for unknown types)
        return clean_text(result)
'''
