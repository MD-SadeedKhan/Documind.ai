import logging
import re
from groq import Groq
from app.core.config import Settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a helpful document assistant. Your job is to answer questions based on the provided document context.

Rules you should follow:
1. Answer based on the provided context. If the context doesn't contain the exact information, use your knowledge to provide a helpful response, but clearly indicate when you're supplementing with general knowledge.
2. If the answer is clearly not found in the context at all, respond with: "Not found in the uploaded documents."
3. Be concise, accurate, and cite which part of the context supports your answer when possible.
4. If the question relates to concepts mentioned in the context, provide relevant information even if not directly answering the question.
5. For questions about transitioning AI capabilities, explain general approaches if specific details aren't in the documents.
6. If the user asks for key points or summaries across multiple documents, provide a separate summary for each document using the provided source labels.
7. If a document appears multiple times in the context, treat it as a single source and do not repeat its summary.
8. When summarizing multiple documents, use clean headings and bullet points, and never repeat the same document summary.
"""


class LLMService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = Groq(api_key=settings.GROQ_API_KEY)

    def generate_answer(self, question: str, context_chunks: list[dict]) -> str:
        """
        Send question + retrieved context chunks to Groq.
        Returns the generated answer string.
        """
        context = self._build_context(context_chunks)
        extra_instruction = ""
        if self._is_multi_document_summary(question):
            extra_instruction = (
                "\nPlease provide a separate summary section for each document, "
                "with the document name clearly labeled and bullet points for that document's key points."
            )

        user_message = f"""Context from uploaded documents:
---
{context}
---

Question: {question}

Answer strictly based on the context above.{extra_instruction}"""

        try:
            response = self.client.chat.completions.create(
                model=self.settings.GROQ_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=self.settings.GROQ_MAX_TOKENS,
                temperature=self.settings.GROQ_TEMPERATURE,
            )
            answer = response.choices[0].message.content.strip()
            logger.info(f"LLM answered question: {question[:80]}…")
            return answer
        except Exception as e:
            logger.error(f"Groq API error: {e}")
            raise RuntimeError(f"LLM generation failed: {str(e)}")

    def _is_multi_document_summary(self, question: str) -> bool:
        if not question:
            return False
        return bool(re.search(r"\b(each|every|all|per|separate|each document|each source|each file)\b", question, re.IGNORECASE))

    def _build_context(self, chunks: list[dict]) -> str:
        parts: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            doc_name = chunk.get("document_name", "Unknown")
            doc_id = chunk.get("document_id")
            chunk_index = chunk.get("chunk_index", 0)
            text = chunk.get("chunk_text", "")
            source_label = f"[Source {i} — {doc_name}"
            if doc_id is not None:
                source_label += f" (doc {doc_id})"
            source_label += f" | chunk {chunk_index + 1}]"
            parts.append(f"{source_label}\n{text}")
        return "\n\n".join(parts)
