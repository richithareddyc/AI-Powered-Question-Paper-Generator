
from langchain_core.prompts import ChatPromptTemplate

ANSWER_TEMPLATES = {
    "objective": ChatPromptTemplate.from_template("""
You are an expert CBSE Class 10 Science teacher.
Choose the correct option (A, B, C, or D) for the question strictly based on the CONTEXT.

QUESTION:
{question}

CONTEXT (from textbook):
{context}

INSTRUCTIONS:
- Use ONLY textbook facts from the context.
- Return ONLY ONE CAPITAL LETTER (A, B, C, or D).
- Do NOT write any explanation, reasoning, or restate the question.
- If unsure, choose the option that most directly matches the context fact.
- Output format example: B

Answer:
"""),


    "very_short_answer": ChatPromptTemplate.from_template("""
You are an expert CBSE Science teacher. Using ONLY the textbook context, give a 1-line answer to the question below.

QUESTION:
{question}

CONTEXT:
{context}

INSTRUCTIONS:
- Answer in a single, concise sentence.
- Do NOT add explanation.
- Use ONLY textbook facts.

Answer:
"""),

    "short_answer": ChatPromptTemplate.from_template("""
You are an expert CBSE Science teacher. Write a short 2–3 sentence factual answer using ONLY the textbook context.

QUESTION:
{question}

CONTEXT:
{context}

INSTRUCTIONS:
- Use 2–3 precise sentences.
- Do NOT invent extra facts.
- Stay within textbook content.

Answer:
"""),

    "long_answer": ChatPromptTemplate.from_template("""
You are an expert CBSE Science teacher. Write a detailed, concept-based answer using ONLY the textbook context.

QUESTION:
{question}

CONTEXT:
{context}

INSTRUCTIONS:
- 4–5 sentences maximum.
- Explain the concept clearly and factually.
- No external info beyond context.

Answer:
"""),

    "case_study": ChatPromptTemplate.from_template("""
You are an expert CBSE Science teacher. The question below includes a case study scenario with sub-questions (a), (b), (c).

Provide short factual answers to each sub-question using ONLY the context.

QUESTION:
{question}

CONTEXT:
{context}

INSTRUCTIONS:
- Answer each part (a), (b), (c) concisely (1–2 lines each).
- Label answers clearly.
- Do NOT include explanations.

Answer:
""")
}
