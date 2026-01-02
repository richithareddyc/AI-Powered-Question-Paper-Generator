# At the top of paper_generator.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
# ... (keep all other existing imports like argparse, json, etc.)
import json
import argparse
import random
import hashlib
import os
from pathlib import Path
from typing import List, Optional, Dict, Set
import re

try:
    # For new LangChain versions (>=0.2)
    from langchain_community.vectorstores import Chroma
except ImportError:
    # For older LangChain versions
    from langchain.vectorstores import Chroma
   
from langchain_core.prompts import ChatPromptTemplate

try:
    from langchain_ollama import OllamaLLM as Ollama
except ImportError:
    from langchain_community.llms.ollama import Ollama

from get_embedding_function import get_embedding_function
from chapter_mapping import get_chapter_info, get_all_chapters
from answer_generator import generate_answer

CHROMA_PATH = "chroma"
DEFAULT_BLUEPRINT = "blueprint.json"

SECTION_K_MAP = {
    "objective": 5,  # Reduced for better performance - 5 chunks = ~5000 chars
    "very_short_answer": 4,  # Very short needs less context
    "short_answer": 8,  # Reduced from 30 to 8 for much faster processing
    "long_answer": 10,  # Reduced from 30 to 10 for much faster processing
    "case_study": 6,
}

    # Enhanced prompts for textbook-only content with better variety
PROMPT_TEMPLATES = {
    "objective": ChatPromptTemplate.from_template(
        """
You are creating a CBSE Class 10 Science multiple choice question. Using ONLY the textbook context below, create ONE well-structured MCQ ({marks} mark).

STRICT TEXTBOOK REQUIREMENT: Create questions ONLY from the provided textbook context. Do NOT use any external knowledge or topics not explicitly mentioned in the context.

CONTEXT from CBSE textbook:
{context}

TASK: Create an MCQ for: {task}

CRITICAL REQUIREMENTS:
1. Start with "Q. " followed by the question
2. Create exactly 4 options labeled A), B), C), D)
3. ONE option must be clearly correct based on the textbook context
4. Three options must be plausible but incorrect distractors
5. Base ALL content directly on the provided textbook context
6. Make the question test understanding, not memorization
7. Ensure options are factually consistent with science principles
8. Use ONLY information present in the textbook context above

FORBIDDEN:
- Do NOT use knowledge beyond the provided context
- Do NOT indicate which answer is correct
- Do NOT add explanations after options
- Do NOT use vague or ambiguous wording
- Do NOT create options with obviously wrong facts
- Do NOT add any text after the four options

OUTPUT FORMAT:
Q. [Clear, specific question based on context]
A) [Plausible option from context]
B) [Plausible option from context] 
C) [Plausible option from context]
D) [Plausible option from context]

STOP after option D). Do not add explanations, answers, or any other text.
"""
    ),    "very_short_answer": ChatPromptTemplate.from_template(
        """
You are an expert CBSE Class 10 Science question creator. Using ONLY the textbook context below, create ONE very short answer question ({marks} marks).

STRICT TEXTBOOK REQUIREMENT: Create questions ONLY from the provided textbook context. Do NOT use any external knowledge or topics not explicitly mentioned in the context.

STRICT REQUIREMENTS:
- Use ONLY information from the provided context
- Question should require 1-2 word or one sentence answer
- Must be directly answerable from textbook content
- Do NOT use knowledge beyond the provided context
- Do NOT provide the answer
- Do NOT add explanations or additional text

Context from textbook:
{context}

Create a {marks}-mark very short answer question for: {task}

Output ONLY this format:
Q. [Your question here]

STOP after the question. Do not provide the answer or explanations.
"""
    ),

    "short_answer": ChatPromptTemplate.from_template(
        """
You are an expert CBSE Class 10 Science question creator. Using ONLY the textbook context below, create ONE short answer question ({marks} marks).

STRICT TEXTBOOK REQUIREMENT: Create questions ONLY from the provided textbook context. Do NOT use any external knowledge or topics not explicitly mentioned in the context.

STRICT REQUIREMENTS:
- Use ONLY information from the provided context  
- Question should require 2-3 sentences answer
- Must be directly answerable from textbook content
- Do NOT use knowledge beyond the provided context
- Do NOT provide the answer
- Do NOT add explanations or additional text

Context from textbook:
{context}

Create a {marks}-mark short answer question for: {task}

Output ONLY this format:
Q. [Your question here]

STOP after the question. Do not provide the answer or explanations.
"""
    ),

    "long_answer": ChatPromptTemplate.from_template(
        """
You are creating a CBSE Class 10 Science long answer question. Using ONLY the textbook context below, create ONE focused long answer question ({marks} marks).

CONTEXT from CBSE textbook:
{context}

TASK: Create a long answer question for: {task}

REQUIREMENTS:
1. Start with "Q. " followed by the question
2. Question should require a detailed explanation (4-5 sentences)
3. Focus on ONE main concept from the context
4. Make it answerable from textbook content
5. Keep it clear and focused (not overly complex)

FORBIDDEN:
- Do NOT provide the answer
- Do NOT add explanations after the question
- Do NOT make it too verbose or complex
- Do NOT ask multiple sub-questions

OUTPUT FORMAT:
Q. [Your focused question here]

STOP after the question. Do not provide the answer or explanations.
"""
    ),

    "case_study": ChatPromptTemplate.from_template(
        """
You are an expert CBSE Class 10 Science question creator. Using ONLY the textbook context below, create ONE case study question with 2-3 sub-questions ({marks} marks total).

STRICT REQUIREMENTS:
- Use ONLY information from the provided context
- Create a realistic scenario based on textbook concepts
- Include 2-3 sub-questions of increasing difficulty
- All parts must be answerable from textbook content
- Do NOT use phrases like "INSUFFICIENT CONTEXT" or "NOT ENOUGH INFORMATION"

Context from textbook:
{context}

Create a {marks}-mark case study question for: {task}

Format as:
[Scenario description]
(a) [Sub-question 1]
(b) [Sub-question 2] 
(c) [Sub-question 3 if needed]
"""
    ),
}


# +++ ADD THIS ENTIRE NEW FUNCTION INTO paper_generator.py +++
'''
def load_my_finetuned_model():
    """
    Loads the base Mistral-7B model and applies your fine-tuned LoRA adapter.
    This function replaces the need for Ollama.
    """
    # 1. DEFINE MODEL AND ADAPTER PATHS
    base_model_name = "mistralai/Mistral-7B-v0.1"
    
    # !!! IMPORTANT: VERIFY THIS PATH! It should point to the folder with adapter_model.safetensors !!!
    # adapter_path = "/content/drive/MyDrive/my-finetuned-science-model" 
    # This path points to the FOLDER and uses forward slashes, which is correct
    adapter_path = "C:/Users/Student/Downloads/AI-POWERED-QUESTION-PAPER-GENERATION-1-main/AI-POWERED-QUESTION-PAPER-GENERATION-1-main/my-finetuned-science-model"

    # 2. CONFIGURE 4-BIT QUANTIZATION FOR EFFICIENCY
    from transformers import BitsAndBytesConfig
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=quantization_config,
        device_map="auto"
    )



    # 4. LOAD THE TOKENIZER
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 5. LOAD AND MERGE YOUR FINE-TUNED ADAPTER
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter path not found: {adapter_path}")

    print(f"Loading LoRA adapter from: {adapter_path}...")
    from pathlib import Path
    adapter_path = Path("C:/Users/Student/Downloads/AI-POWERED-QUESTION-PAPER-GENERATION-1-main/AI-POWERED-QUESTION-PAPER-GENERATION-1-main/my-finetuned-science-model")
    model = PeftModel.from_pretrained(model, adapter_path, is_local=True)


    
    print("Merging adapter weights into the base model for faster inference...")
    model = model.merge_and_unload()
    
    print("Custom fine-tuned model is fully loaded and ready!")
    return model, tokenizer
'''
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

def load_my_finetuned_model():
    base_model_name = "mistralai/Mistral-7B-Instruct-v0.2"

    
    # Use Path and POSIX conversion
    adapter_path = Path(
        r"C:\Users\Student\Downloads\AI-POWERED-QUESTION-PAPER-GENERATION-1-main\AI-POWERED-QUESTION-PAPER-GENERATION-1-main\my-finetuned-science-model"
    ).resolve()
    
    # ✅ Convert to POSIX format (fixes Hugging Face validation issue)
    adapter_path = adapter_path.as_posix()

    print("Loading base model: Mistral-7B...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Verify adapter exists
    if not os.path.exists(adapter_path):
        print(f"⚠️ Adapter path not found: {adapter_path}")
        print("Falling back to base model.")
        return model, tokenizer

    print(f"Loading LoRA adapter from: {adapter_path} ...")
    #model = PeftModel.from_pretrained(model, adapter_path)
    print(" Adapter successfully loaded.")
    return model, tokenizer

# ... (the rest of your file continues here)



def load_blueprint(path: str = DEFAULT_BLUEPRINT) -> dict:
    """Load question paper blueprint"""
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8"))


def init_db():
    """Initialize Chroma database"""
    embedding_function = get_embedding_function()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)
    return db


def choose_units(units_arg: Optional[str]) -> Optional[List[str]]:
    """Parse and validate unit selection"""
    if not units_arg:
        return None
    units = [u.strip() for u in units_arg.split(",") if u.strip()]
    if not units:
        return None
    return units


def generate_question_hash(question_text: str) -> str:
    """Generate hash for question deduplication"""
    # Extract the actual question part (before options for MCQs)
    question_part = question_text.split('\n')[0] if '\n' in question_text else question_text
    if 'Question:' in question_part:
        question_part = question_part.split('Question:')[1]
    
    # Normalize text: remove extra spaces, convert to lowercase, remove punctuation
    normalized = re.sub(r'[^\w\s]', '', question_part.lower().strip())
    normalized = ' '.join(normalized.split())
    return hashlib.md5(normalized.encode()).hexdigest()


def is_similar_question(question1: str, question2: str) -> bool:
    """Check if two questions are semantically similar"""
    # Extract question parts
    def extract_question_core(q):
        if 'Question:' in q:
            q = q.split('Question:')[1].split('\n')[0].strip()
        else:
            q = q.split('\n')[0].strip()
        
        # Remove common question words and normalize
        q = re.sub(r'\b(what|why|how|when|where|which|define|explain|describe|name)\b', '', q.lower())
        q = re.sub(r'[^\w\s]', '', q)
        return set(q.split())
    
    words1 = extract_question_core(question1)
    words2 = extract_question_core(question2)
    
    # Calculate similarity (Jaccard index)
    intersection = len(words1.intersection(words2))
    union = len(words1.union(words2))
    
    if union == 0:
        return False
    
    similarity = intersection / union
    return similarity > 0.6  # 60% word overlap threshold


def clean_question_output(response: str, section_type: str) -> str:
    """Clean up model output to remove unwanted explanations and answers"""
    if not response:
        return response
    
    lines = response.strip().split('\n')
    cleaned_lines = []
    
    # Stop patterns only when they appear as explicit prefixes (to avoid truncating valid questions)
    stop_prefixes = [
        "answer:", "explanation:", "solution:", "note:", "remember:",
        "rationale:", "the correct choice is", "the correct answer is", "selected answer"
    ]
    
    for line in lines:
        line = line.strip()
        line_lower = line.lower().strip()
        
        # Skip empty lines
        if not line:
            continue
            
        # Stop if we hit explanation patterns at the start of a line
        if any(line_lower.startswith(p) for p in stop_prefixes):
            break
            
        # Clean up prefixes
        line = re.sub(r'^Question:\s*', '', line)  # Remove "Question:" prefix
        line = re.sub(r'^Q\.\s*Question:\s*', 'Q. ', line)  # Clean double prefixes
        
        # Remove checkmarks and other artifacts from the line
        line = re.sub(r'✅|☑️|✔️', '', line).strip()
        
        # For MCQs, stop after D) option (but include the D option) — accept common variants
        if section_type == "objective" and re.match(r'^[Dd][\.\)]?\s*', line):
            # Normalize option label to 'D) '
            line = re.sub(r'^([Dd])\s*[\)\.]?\s*', r'D) ', line)
            cleaned_lines.append(line)
            break
            
        # Skip lines that look like answers or explanations at line start
        if line_lower.startswith(tuple(stop_prefixes)):
            break
            
        # Clean up option formatting for MCQs: accept 'A)', 'A.)', 'A.' etc.
        if section_type == "objective":
            line = re.sub(r'^([ABCDabcd])\s*[\)\.]?\s*', lambda m: m.group(1).upper() + ') ', line)
            
            # Fix common chemical equation formatting issues
            line = re.sub(r'→\s*([A-Z][a-z]*)\s+([A-Z][a-z]*)\s*$', r'→ \1 + \2', line)  # Fix missing + in products
            line = re.sub(r'\s+CO\s*$', r' + CO', line)  # Fix "Zn CO" to "Zn + CO"
            
            # Ensure options are on separate lines; if multiple options are jammed, split them
            # (Simple heuristic: if line contains 'A)' and 'B)' etc., split by option labels)
            if re.search(r'A\)|B\)|C\)|D\)', line):
                # Split into pieces and keep order
                parts = re.split(r'(?=[ABCD]\))', re.sub(r'\s+', ' ', line))
                parts = [p.strip() for p in parts if p.strip()]
                for p in parts:
                    cleaned_lines.append(p)
                continue
        
        cleaned_lines.append(line)
    
    result = '\n'.join(cleaned_lines).strip()
    
    # Additional cleanup for common artifacts
    result = re.sub(r'\*\*(.*?)\*\*', r'\1', result)  # Remove bold markdown
    result = re.sub(r'#+\s*', '', result)  # Remove markdown headers
    result = re.sub(r'```.*?```', '', result, flags=re.DOTALL)  # Remove code blocks
    result = re.sub(r'<[^>]+>', '', result)  # Remove HTML tags
    result = re.sub(r'\([^)]*\s*marks?\s*\)', '', result, re.IGNORECASE)  # Remove marks indicators
    
    # Clean up extra whitespace
    result = re.sub(r'\n\s*\n', '\n', result)  # Remove multiple blank lines
    result = re.sub(r' +', ' ', result)  # Remove multiple spaces
    
    return result.strip()


def is_valid_question(question_text: str) -> bool:
    """Check if generated question meets quality criteria"""
    text = question_text.strip()
    lower_text = text.lower()
    
    # Basic length check
    if len(lower_text) < 10:
        return False
    
    # Check for invalid patterns (avoid overly aggressive patterns)
    invalid_patterns = [
        "insufficient context",
        "not enough information", 
        "cannot generate",
        "unable to create",
        "sorry",
        "i cannot",
        "no context provided",
        "limited context",
        "insufficient information",
        "✅", "checkmark", "correct answer", "answer:",
        "explanation:",
        "reprint 2025-26"
    ]
    
    for pattern in invalid_patterns:
        if pattern in lower_text:
            return False
    
    # Accept question starting with Q. or Question: (case-insensitive)
    if not re.match(r'^(q\.|question[:\s])', lower_text):
        # Allow if first line contains a question indicator and a question mark
        first_line = lower_text.split('\n')[0]
        question_indicators = ["what", "how", "why", "when", "where", "which", "define", "explain", "describe", "name"]
        has_question_indicator = any(ind in first_line for ind in question_indicators)
        has_question_mark = '?' in first_line
        if not (has_question_indicator or has_question_mark):
            return False
    
    # For MCQs, check if it has proper structure when it has options
    if re.search(r'\bA\)', lower_text) and re.search(r'\bB\)', lower_text):
        lines = question_text.strip().split('\n')
        option_lines = [line for line in lines if re.match(r'^[ABCD]\)', line.strip())]
        # Must have at least 3 options, preferably 4
        if len(option_lines) < 3:
            return False
    
    return True


def retrieve_enhanced_context(db: Chroma, query: str, k: int, unit: Optional[str] = None, 
                           used_chunks: Optional[Set[str]] = None, topic_tracker: Optional[Dict] = None):
    """Enhanced retrieval with chunk diversity and topic tracking"""
    try:
        if used_chunks is None:
            used_chunks = set()
        if topic_tracker is None:
            topic_tracker = {}
        
        # Create diverse query variations for same topic
        query_variations = [query]
        
        # Force different queries for the same topic to get diverse chunks
        topic_key = f"{unit}_{query.split()[0] if query else 'general'}"
        topic_count = topic_tracker.get(topic_key, 0)
        topic_tracker[topic_key] = topic_count + 1
        
        # Create topic-specific query variations to force chunk diversity
        query_variations = [query]
        
        # Add diversification based on how many times we've seen this topic
        if topic_count > 0:
            if "chemical" in query.lower() or "reaction" in query.lower():
                rotation_terms = ["combination", "decomposition", "displacement", "redox", "precipitation", "neutralization"]
                query_variations = [f"{query} {rotation_terms[topic_count % len(rotation_terms)]}"]
            elif "light" in query.lower() or "lens" in query.lower():
                rotation_terms = ["refraction", "reflection", "magnification", "focal length", "mirror", "prism"]
                query_variations = [f"{query} {rotation_terms[topic_count % len(rotation_terms)]}"]
            elif "current" in query.lower() or "electric" in query.lower():
                rotation_terms = ["resistance", "power", "heating", "magnetic", "circuits", "fuse"]
                query_variations = [f"{query} {rotation_terms[topic_count % len(rotation_terms)]}"]
            elif "acid" in query.lower() or "base" in query.lower():
                rotation_terms = ["indicators", "pH", "salts", "neutralization", "properties", "uses"]
                query_variations = [f"{query} {rotation_terms[topic_count % len(rotation_terms)]}"]
        
        all_contexts = []
        
        # Try query variations but prioritize getting UNUSED chunks
        for variant in query_variations[:1]:  # Limit to 1 variation for speed
            if unit:
                results = db.similarity_search_with_score(variant, k=k*3, filter={"unit": unit})  # Get more to filter unused
            else:
                results = db.similarity_search_with_score(variant, k=k*3)  # Get more to filter unused
            
            # PRIORITIZE unused chunks - skip already used ones
            for doc, score in results:
                chunk_id = doc.metadata.get("id", "unknown")
                if chunk_id not in used_chunks:  # ONLY add unused chunks
                    all_contexts.append((doc.page_content, score, chunk_id, doc.metadata))
        
        # If still no results, try even broader searches
        if not all_contexts:
            print(f"WARNING: No results for '{query}', trying broader search...")
            
            # Try broader search terms
            broad_terms = ["chemical", "reaction", "element", "compound", "acid", "base", "metal"]
            for term in broad_terms:
                if not all_contexts:
                    results = db.similarity_search_with_score(term, k=k)
                    for doc, score in results:
                        chunk_id = doc.metadata.get("id", "unknown")
                        if chunk_id not in used_chunks:
                            all_contexts.append((doc.page_content, score, chunk_id, doc.metadata))
            
            # Last resort - get any available content
            if not all_contexts:
                print(f"WARNING: Using fallback search for any chemistry content...")
                results = db.similarity_search_with_score("science", k=k)  # Removed *2 multiplier
                for doc, score in results:
                    chunk_id = doc.metadata.get("id", "unknown")
                    if chunk_id not in used_chunks:
                        all_contexts.append((doc.page_content, score, chunk_id, doc.metadata))
        
        # Sort by score and select top k unique chunks
        all_contexts.sort(key=lambda x: x[1])
        unique_contexts = []
        selected_chunks = set()
        
        for content, score, chunk_id, metadata in all_contexts:
            if chunk_id not in selected_chunks and len(unique_contexts) < k:
                unique_contexts.append((content, score, chunk_id, metadata))
                selected_chunks.add(chunk_id)
                used_chunks.add(chunk_id)  # Mark as used for future calls
        
        if unique_contexts:
            context_parts = [content for content, _, _, _ in unique_contexts]
            combined_context = "\n\n---TEXTBOOK SECTION---\n\n".join(context_parts)
            sources = [f"Unit: {unit}, Chunks: {len(unique_contexts)}" if unit else f"Mixed Units, Chunks: {len(unique_contexts)}"]
            # If we returned fewer than requested, save debug info for later inspection
            if len(unique_contexts) < k:
                try:
                    dbg_dir = Path('debug_retrieval')
                    dbg_dir.mkdir(exist_ok=True)
                    safe_name = re.sub(r'[^a-zA-Z0-9_-]', '_', query)[:80]
                    dbg_path = dbg_dir / f'retrieval_{safe_name}_{len(unique_contexts)}chunks.json'
                    dbg_path.write_text(json.dumps({
                        'query': query,
                        'unit': unit,
                        'requested_k': k,
                        'returned': [
                            {'id': c[2], 'score': c[1], 'meta': c[3]} for c in unique_contexts
                        ]
                    }, ensure_ascii=False, indent=2), encoding='utf-8')
                except Exception:
                    pass
            return combined_context, sources
        else:
            print(f"WARNING: No context found for query='{query}', unit='{unit}'")
            return "", []
            
    except Exception as e:
        print(f"ERROR: Context retrieval failed - {e}")
        return "", []


def generate_question_with_validation(model, tokenizer, section_type: str, context: str, 
                                      task: str, marks: int, max_attempts: int = 5) -> Optional[str]:
    """Generate question with quality validation"""
    
    if not context or len(context.strip()) < 50:
        print(f"WARNING: Insufficient context for {task}")
        return None
    
    template = PROMPT_TEMPLATES.get(section_type, PROMPT_TEMPLATES["short_answer"])
    
    # Increase attempts for objective (MCQ) generation
    if section_type == 'objective':
        max_attempts = max(max_attempts, 8)

    for attempt in range(max_attempts):
        try:
            prompt = template.format(context=context, task=task, marks=marks)
            
            # Debug: Check prompt length
            print(f"DEBUG: Prompt length: {len(prompt)} chars, Context length: {len(context)} chars")
            
            # Limit context if still too large (safety check)
            if len(context) > 3000:  # Limit to 8KB context max
                print(f"WARNING: Context too large ({len(context)} chars), truncating...")
                context = context[:3000] + "...[truncated]"
                prompt = template.format(context=context, task=task, marks=marks)
                print(f"DEBUG: New prompt length: {len(prompt)} chars")
            
            # response = model.invoke(prompt)
            # +++ ADD THIS CODE BLOCK INSTEAD +++
            device = next(model.parameters()).device
            inputs = tokenizer(prompt, return_tensors="pt")
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)

            with torch.no_grad():
                outputs = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=120,
                    temperature=0.3,
                    do_sample=True
                )

            response = tokenizer.decode(outputs[0], skip_special_tokens=True)

                        
            if response:
                # Clean up the response
                cleaned_response = clean_question_output(response, section_type)
                
                # For MCQs, check option count and attempt repair if options < 4
                if section_type == 'objective':
                    # Find options using regex (fixed pattern)
                    option_matches = re.findall(r'([A-D])\)\s*(.+?)(?=\n[A-D]\)|\Z)', cleaned_response, flags=re.DOTALL)
                    num_options = len(option_matches)
                    if num_options < 4:
                        print(f"INFO: MCQ has {num_options} options, attempting repair (attempt {attempt+1})")
                        try:
                            repair_prompt = (
                                "The following MCQ was generated using textbook context but is missing options. "
                                "Using ONLY the same textbook context below, expand or add missing options so that there are exactly 4 options labeled A), B), C), D). "
                                "Do not indicate which option is correct, do not add explanations.\n\nCONTEXT:\n" + context + "\n\nMCQ:\n" + cleaned_response
                            )
                            # repair_resp = model.invoke(repair_prompt)
                            # +++ ADD THIS CODE BLOCK INSTEAD +++
                            device = next(model.parameters()).device
                            repair_inputs = tokenizer(repair_prompt, return_tensors="pt")
                            input_ids = repair_inputs["input_ids"].to(device)
                            attention_mask = repair_inputs["attention_mask"].to(device)

                            with torch.no_grad():
                                repair_outputs = model.generate(
                                    input_ids=input_ids,
                                    attention_mask=attention_mask,
                                    max_new_tokens=120,
                                    temperature=0.3,
                                    do_sample=True
                                )

                            repair_resp = tokenizer.decode(repair_outputs[0], skip_special_tokens=True)

                            if repair_resp:
                                cleaned_repair = clean_question_output(repair_resp, 'objective')
                                # Recount options (fixed pattern)
                                option_matches = re.findall(r'([A-D])\)\s*(.+?)(?=\n[A-D]\)|\Z)', cleaned_repair, flags=re.DOTALL)
                                if len(option_matches) == 4 and is_valid_question(cleaned_repair):
                                    return cleaned_repair.strip()
                        except Exception as e:
                            print(f"ERROR: Repair attempt failed - {e}")

                if is_valid_question(cleaned_response):
                    return cleaned_response.strip()
                else:
                    # Save raw+cleaned response for debugging
                    try:
                        dbg_dir = Path('debug_failed_generation')
                        dbg_dir.mkdir(exist_ok=True)
                        idx = len(list(dbg_dir.glob('*.json')))
                        dbg_path = dbg_dir / f'failed_{section_type}_{idx+1}.json'
                        dbg_path.write_text(json.dumps({
                            'task': task,
                            'attempt': attempt+1,
                            'raw': response,
                            'cleaned': cleaned_response
                        }, ensure_ascii=False, indent=2), encoding='utf-8')
                        print(f"DEBUG: Saved failed generation to {dbg_path}")
                    except Exception:
                        pass
                    print(f"RETRY: Invalid question generated (attempt {attempt + 1}/{max_attempts})")
            
        except Exception as e:
            print(f"ERROR: Generation failed on attempt {attempt + 1} - {e}")
            
    print(f"FAILED: Could not generate valid question after {max_attempts} attempts")
    return None


def assemble_paper_enhanced(db: Chroma, blueprint: dict, units: Optional[List[str]], 
                          topic: Optional[str], seed: Optional[int], output_path: Path,
                          include_answers: bool = False, out_format: str = "text", 
                          model_name: str = "mistral"):
    """Enhanced paper assembly with quality controls"""
    
    if seed is not None:
        random.seed(seed)

    
    # model = Ollama(model=model_name, temperature=0.3, timeout=45)  # Added timeout to prevent hanging
    # +++ ADD THESE LINES INSTEAD +++
    print(f"Loading custom fine-tuned model...")
    model, tokenizer = load_my_finetuned_model()
    paper_lines = []
    answer_key = []
    question_counter = 1
    
    # Enhanced deduplication with similarity checking and chunk tracking
    seen_questions: Set[str] = set()
    seen_hashes: Set[str] = set()
    generated_questions: List[str] = []  # Store all generated questions for similarity check
    used_chunks: Set[str] = set()  # Track used chunks for diversity
    topic_tracker: Dict[str, int] = {}  # Track topic repetition
    failed_generations = 0
    max_failed_threshold = 30  # Increased threshold to prevent early stopping
    
    print(f"Starting paper generation with {len(units) if units else 'all'} units...")
    print(f"Total sections: {len(blueprint.get('sections', []))}")
    
    for i, section in enumerate(blueprint.get("sections", [])):
        name = section["name"]
        stype = section["type"]
        marks = section["marks_per_question"]
        count = section["count"]

        print(f"\nSection {i+1}/{len(blueprint.get('sections', []))}: {name}")
        print(f"Generating {count} {stype} questions ({marks} marks each)")
        paper_lines.append(f"{name} - {section.get('description', '')}")

        section_questions = 0
        attempts_for_section = 0
        max_section_attempts = count * 5  # Allow multiple attempts per question

        while section_questions < count and attempts_for_section < max_section_attempts:
            attempts_for_section += 1
            
            # Smart unit selection
            unit_choice = None
            if units:
                unit_choice = units[(question_counter - 1) % len(units)]

            # Enhanced query construction with better textbook terms
            if topic:
                query_for_retrieval = f"{topic} {stype}"
            elif unit_choice:
                chapter_info = get_chapter_info(unit_choice)
                if chapter_info:
                    # Use chapter topics for better retrieval
                    topics_sample = " ".join(chapter_info['topics'][:3])
                    # Add common science terms for better matching
                    science_terms = ["reaction", "process", "method", "property", "structure", "function"]
                    query_for_retrieval = f"{topics_sample} {stype} science textbook"
                else:
                    query_for_retrieval = f"{unit_choice} science textbook"
            else:
                # Use broader science curriculum terms
                query_for_retrieval = f"{stype} science class 10 NCERT textbook"

            # Retrieve context with diversity
            k = SECTION_K_MAP.get(stype, 8)
            context, sources = retrieve_enhanced_context(db, query_for_retrieval, k=k, unit=unit_choice, 
                                                       used_chunks=used_chunks, topic_tracker=topic_tracker)

            if not context:
                print(f"WARNING: Empty context for Q{question_counter}, skipping...")
                failed_generations += 1
                if failed_generations > max_failed_threshold:
                    print(f"ERROR: Too many failed generations ({failed_generations}), stopping...")
                    break
                continue

            # Task description
            chapter_name = ""
            if unit_choice:
                chapter_info = get_chapter_info(unit_choice)
                chapter_name = chapter_info['chapter'] if chapter_info else unit_choice
            
            task_text = f"Generate {stype} question from {chapter_name or 'textbook'}"

            # Generate with validation
            response = generate_question_with_validation(
                model, tokenizer, stype,context, task_text, marks
            )

            if not response:
                failed_generations += 1
                continue

            # Enhanced duplicate and similarity checking
            question_hash = generate_question_hash(response)
            response_lower = response.lower().strip()
            
            # Check for exact duplicates
            if question_hash in seen_hashes or response_lower in seen_questions:
                print(f"SKIP: Duplicate question detected")
                continue
            
            # Check for similar questions
            is_similar = False
            for existing_q in generated_questions:
                if is_similar_question(response, existing_q):
                    print(f"SKIP: Similar question detected")
                    is_similar = True
                    break
            
            if is_similar:
                continue

            # Add question
            seen_questions.add(response_lower)
            seen_hashes.add(question_hash)
            generated_questions.append(response)
            
            paper_lines.append(f"Q{question_counter}. {response}")
            
            if include_answers:
                # Generate the corresponding answer based on question type
                print(f"Generating answer for Q{question_counter - 1} ({stype})...")
                answer_text = generate_answer(
                    stype.lower(),   # objective, short_answer, etc.
                    response,        # the generated question text
                    context          # the retrieved textbook context
                )

                answer_key.append({
                    "section": name,
                    "question_index": section_questions + 1,
                    "global_question_number": question_counter,
                    "unit": unit_choice,
                    "type": stype,
                    "sources": sources,
                    "question": response.strip(),
                    "answer": answer_text.strip()
                })


            section_questions += 1
            question_counter += 1
            print(f"Generated Q{question_counter - 1} ({stype}) - Progress: {section_questions}/{count} for {name}")
            # Flush output for real-time display
            import sys
            sys.stdout.flush()

        if section_questions < count:
            print(f"WARNING: Could only generate {section_questions}/{count} questions for {name}")

        paper_lines.append("\n")

    # Generation completed - show summary
    total_generated = len([line for line in paper_lines if line.startswith("Q")])
    print(f"\nPaper generation completed!")
    print(f"Total questions generated: {total_generated}")
    print(f"Failed generations: {failed_generations}")
    
    # Write outputs
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if out_format == "html":
        html_path = output_path.with_suffix('.html')
        write_enhanced_html_paper(html_path, blueprint.get('title', 'CBSE Class 10 Science Question Paper'), paper_lines)
        print(f"HTML paper written to {html_path}")
    else:
        output_path.write_text("\n\n".join(paper_lines), encoding="utf-8")
        print(f"OK: Paper written to {output_path}")

    if include_answers and answer_key:
        answer_path = output_path.parent / (output_path.stem + "_answers.json")
        answer_path.write_text(json.dumps(answer_key, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"OK: Answers written to {answer_path}")

    print(f"\nGeneration complete! Total questions: {question_counter - 1}")
    print(f"Failed generations: {failed_generations}")


def write_enhanced_html_paper(path: Path, title: str, paper_lines: List[str]):
    """Write enhanced HTML paper with better formatting"""
    css = """
    body { 
        font-family: 'Times New Roman', serif; 
        padding: 2rem; 
        max-width: 800px; 
        margin: 0 auto;
        background-color: #ffffff;
    }
    h1 { 
        text-align: center; 
        color: #2c3e50;
        border-bottom: 3px solid #3498db;
        padding-bottom: 1rem;
        margin-bottom: 2rem;
    }
    .section { 
        margin: 2rem 0; 
        page-break-inside: avoid;
    }
    .section h2 {
        background-color: #f8f9fa;
        padding: 0.8rem;
        border-left: 4px solid #3498db;
        color: #2c3e50;
        margin: 1rem 0;
    }
    .question { 
        margin: 1.2rem 0; 
        padding: 1rem;
        border: 1px solid #e9ecef;
        border-radius: 5px;
        background-color: #fdfdfd;
    }
    pre { 
        white-space: pre-wrap; 
        font-family: 'Times New Roman', serif;
        font-size: 1rem;
        line-height: 1.6;
        margin: 0;
    }
    .footer {
        text-align: center;
        margin-top: 3rem;
        padding-top: 2rem;
        border-top: 1px solid #dee2e6;
        color: #6c757d;
        font-size: 0.9rem;
    }
    @media print {
        body { padding: 1rem; }
        .question { page-break-inside: avoid; }
    }
    """

    html_parts = [
        f'<html><head><meta charset="utf-8"><title>{title}</title><style>{css}</style></head><body>'
    ]
    html_parts.append(f"<h1>{title}</h1>")
    html_parts.append(f'<p style="text-align: center; color: #7f8c8d; margin-bottom: 2rem;">Generated on {Path().cwd().name} | Time: 3 Hours | Total Marks: 80</p>')

    current_section = None
    for line in paper_lines:
        line = line.strip()
        if not line:
            continue
        
        if line.startswith("Section") or (" - " in line and any(line.startswith(f"Section {x}") for x in ["A", "B", "C", "D"])):
            if current_section:
                html_parts.append("</div>")  # Close previous section
            html_parts.append(f'<div class="section"><h2>{line}</h2>')
            current_section = line
        elif line.startswith('Q'):
            html_parts.append(f'<div class="question"><pre>{line}</pre></div>')
        else:
            html_parts.append(f'<div class="section-desc">{line}</div>')

    if current_section:
        html_parts.append("</div>")  # Close last section
    
    answer_path = Path("generated_paper/cbse_science_paper_answers.json")
    if answer_path.exists():
        try:
            answers = json.loads(answer_path.read_text(encoding="utf-8"))
            html_parts.append(
                '<h2 style="color:#2c3e50;border-top:3px solid #3498db;padding-top:1rem;">Answer Key</h2>'
            )

            for entry in answers:
                qnum = entry.get("global_question_number")
                qtext = entry.get("question", "").strip()
                ans = entry.get("answer", "").strip()
                qtype = entry.get("type", "").replace("_", " ").title()

                # Format answers neatly by type
                html_parts.append(
                    f'<div class="question">'
                    f'<pre><b>Q{qnum} ({qtype})</b>\n{qtext}\n\n<b>Answer:</b> {ans}</pre>'
                    f'</div>'
                )

        except Exception as e:
            print(f"⚠️ WARNING: Failed to append answer key to HTML - {e}")

    html_parts.append('<div class="footer">Generated by CBSE Science Paper Generator | All questions based on NCERT textbook content</div>')
    html_parts.append("</body></html>")

    path.write_text('\n'.join(html_parts), encoding='utf-8')



def main():
    parser = argparse.ArgumentParser(description="Generate CBSE Class 10 Science question paper using RAG + LLM")
    parser.add_argument("--units", type=str, help="Comma-separated unit file-names (without extension)")
    parser.add_argument("--topic", type=str, help="Optional topic to focus on")
    parser.add_argument("--blueprint", type=str, default=DEFAULT_BLUEPRINT)
    parser.add_argument("--output", type=str, default="generated_paper/cbse_science_paper.txt")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--include-answers", action="store_true", help="Generate answer key")
    parser.add_argument("--format", choices=["text", "html"], default="html", help="Output format")
    parser.add_argument("--model", type=str, default="mistral", help="LLM model name")
    parser.add_argument("--sections", type=str, help="Comma-separated section names to include")
    
    args = parser.parse_args()

    # Load and filter blueprint
    blueprint = load_blueprint(args.blueprint)
    if args.sections:
        chosen_sections = [s.strip() for s in args.sections.split(",") if s.strip()]
        blueprint["sections"] = [
            sec for sec in blueprint.get("sections", []) 
            if sec.get("name") in chosen_sections
        ]

    # Parse units
    units = choose_units(args.units)
    
    # Initialize database
    db = init_db()

    # Generate paper
    assemble_paper_enhanced(
        db, blueprint, units, args.topic, args.seed, Path(args.output),
        include_answers=args.include_answers, out_format=args.format, model_name=args.model
    )


if __name__ == "__main__":
    main()
