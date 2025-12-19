#!/usr/bin/env python3
"""
GPT API 기반 답변 생성 모듈
OpenAI GPT-3.5/4를 사용한 정확한 답변 생성
"""

import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import json
import time
from pathlib import Path

# Load environment variables
try:
    from dotenv import load_dotenv
    # Load .env file if it exists
    env_path = Path(__file__).parent.parent / '.env'
    if env_path.exists():
        load_dotenv(env_path)
        print(f"Loaded environment from {env_path}")
except ImportError:
    pass  # dotenv not installed, rely on system environment

# OpenAI 라이브러리
try:
    import openai
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    print("WARNING: OpenAI library not found. Install with: pip install openai")

from .data_structures import Document

@dataclass
class GeneratedAnswer:
    """생성된 답변"""
    question: str
    answer: str
    context_used: str
    model_name: str
    num_docs_used: int
    tokens_used: int = 0
    cost: float = 0.0

class GPTAnswerGenerator:
    """GPT API 기반 답변 생성기"""

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-5-nano"):
        """
        Args:
            api_key: OpenAI API 키 (환경변수 OPENAI_API_KEY로도 설정 가능)
            model: 사용할 모델 ("gpt-5-nano", "gpt-4o-mini", "gpt-4", "gpt-3.5-turbo")
        """
        self.model_name = model

        if not HAS_OPENAI:
            raise ImportError("OpenAI 라이브러리가 필요합니다. pip install openai")

        # API 키 설정
        if api_key:
            self.api_key = api_key
        else:
            self.api_key = os.getenv("OPENAI_API_KEY")
            if not self.api_key:
                # Try loading from .env file again
                try:
                    from dotenv import load_dotenv
                    load_dotenv()
                    self.api_key = os.getenv("OPENAI_API_KEY")
                except:
                    pass

        if not self.api_key:
            raise ValueError(
                "OpenAI API 키가 필요합니다. "
                "환경변수 OPENAI_API_KEY를 설정하거나 api_key 파라미터로 전달하세요."
            )

        # OpenAI 클라이언트 초기화
        # 더 긴 timeout과 retry 설정으로 connection 안정성 향상
        try:
            self.client = OpenAI(
                api_key=self.api_key,
                timeout=60.0,  # 60초 timeout (기본값보다 길게)
                max_retries=2   # 클라이언트 레벨에서도 재시도
            )
            print(f"GPT Answer Generator initialized successfully (model: {model})")
            print(f"  → Timeout: 60s, Client retries: 2")
        except Exception as e:
            print(f"❌ Failed to initialize OpenAI client: {type(e).__name__}: {e}")
            raise

    def generate_answer(self, question: str, documents: List[Document],
                       question_type: Optional[str] = None) -> GeneratedAnswer:
        """
        검색된 문서를 기반으로 GPT로 답변 생성

        Args:
            question: 사용자 질문
            documents: 검색된 문서 리스트
            question_type: 질문 타입 (bridge, comparison 등)

        Returns:
            GeneratedAnswer: 생성된 답변
        """

        # 문서를 relevance score로 정렬 (높은 것부터)
        sorted_docs = sorted(documents, key=lambda d: d.relevance_score, reverse=True)

        # 컨텍스트 생성
        context = self._create_context(sorted_docs, question_type)

        # GPT로 답변 생성
        try:
            answer, tokens_used, cost = self._generate_with_gpt(question, context, question_type)
        except Exception as e:
            import traceback
            print(f"⚠️ GPT API 오류 (after 3 retries): {type(e).__name__}: {e}")
            # Uncomment for debugging:
            # traceback.print_exc()

            # 폴백: 간단한 추출
            answer = self._fallback_extraction(question, context)
            tokens_used = 0
            cost = 0.0

        return GeneratedAnswer(
            question=question,
            answer=answer,
            context_used=context[:500] + "..." if len(context) > 500 else context,
            model_name=self.model_name,
            num_docs_used=len(sorted_docs),
            tokens_used=tokens_used,
            cost=cost
        )

    def _create_context(self, documents: List[Document], question_type: Optional[str] = None) -> str:
        """문서 리스트를 하나의 컨텍스트 문자열로 변환

        - 문서 제목 포함
        - Relevance score 표시
        - Multi-hop 질문의 경우 연결 힌트 추가
        """
        context_parts = []

        for i, doc in enumerate(documents, 1):
            # 문서 제목 추출
            title = doc.metadata.get('title', f'Document {i}') if doc.metadata else f'Document {i}'

            # 문서 헤더 생성 (제목과 relevance score 포함)
            header = f"[Document {i}: {title}] (Relevance: {doc.relevance_score:.3f})"

            # 전체 내용 사용 (SETR 논문 방법론을 따름 - 문서 자르기 없음)
            content = doc.content.strip()

            # 전체 문서 컨텍스트 구성
            doc_context = f"{header}\n{content}"
            context_parts.append(doc_context)

        # Bridge/Comparison 질문의 경우 힌트 추가
        if question_type == "bridge" and len(context_parts) > 1:
            context_parts.insert(0, "💡 Hint: This is a bridge question. Look for connections between entities across documents.")
        elif question_type == "comparison" and len(context_parts) > 1:
            context_parts.insert(0, "💡 Hint: This is a comparison question. Compare information about multiple entities.")

        return "\n\n".join(context_parts)

    def _generate_with_gpt(self, question: str, context: str, question_type: Optional[str] = None, max_retries: int = 3) -> tuple[str, int, float]:
        """GPT API로 답변 생성 (재시도 로직 포함)"""

        # 시스템 프롬프트 - Multi-hop에 특화
        system_prompt = """You are an expert at answering multi-hop questions using provided documents.

IMPORTANT INSTRUCTIONS:
1. Read ALL documents carefully - the answer often requires combining information from multiple documents
2. For bridge questions: Find connections between entities across different documents
3. For comparison questions: Compare attributes of multiple entities mentioned
4. Be SPECIFIC and PRECISE - use exact names, dates, and facts from the documents
5. If you find partial information, still provide what you can find
6. The document titles often contain key entities - pay attention to them

ANSWER FORMAT:
- Give ONLY the direct answer as a SHORT PHRASE (2-5 words maximum)
- Do NOT write complete sentences with subjects and verbs
- Do NOT include phrases like "According to", "Based on", "The documents state", etc.
- Just provide the core answer directly
- Examples:
  Q: "Which university did Pavel Durov attend?" → A: "Saint Petersburg State University"
  Q: "When was VKontakte founded?" → A: "2006"
  Q: "Who founded the company?" → A: "Pavel Durov"
  Q: "What is the capital of France?" → A: "Paris"
"""

        # Question type별 추가 지시
        if question_type == "bridge":
            system_prompt += "\n\nThis is a BRIDGE question - look for information that connects entities across documents."
        elif question_type == "comparison":
            system_prompt += "\n\nThis is a COMPARISON question - compare the requested attributes of the entities mentioned."

        # 사용자 프롬프트 - 더 명확하게
        user_prompt = f"""Documents (ordered by relevance):
{context}

Question: {question}

Please provide a direct and specific answer based ONLY on the information in the documents above:"""

        # GPT-5-nano has different parameter requirements
        completion_params = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        }

        # Use max_completion_tokens for newer models, max_tokens for older ones
        if "gpt-5" in self.model_name or "gpt-4o" in self.model_name:
            completion_params["max_completion_tokens"] = 300  # Increased from 150
            # GPT-5-nano only supports default temperature (1.0)
            # Don't set temperature, top_p, frequency_penalty, presence_penalty
        else:
            completion_params["max_tokens"] = 300  # Increased from 150
            completion_params["temperature"] = 0.1
            completion_params["top_p"] = 0.9
            completion_params["frequency_penalty"] = 0.0
            completion_params["presence_penalty"] = 0.0

        # 재시도 로직 포함 (강화된 버전)
        last_error = None
        for attempt in range(max_retries):
            try:
                # GPT API 호출
                start_time = time.time()
                response = self.client.chat.completions.create(**completion_params)

                # 응답 추출
                answer = response.choices[0].message.content.strip()

                # 토큰 및 비용 계산
                tokens_used = response.usage.total_tokens if response.usage else 0

                # 대략적인 비용 계산 (달러)
                if self.model_name == "gpt-3.5-turbo":
                    cost = tokens_used * 0.000001  # $0.001 per 1K tokens
                elif self.model_name.startswith("gpt-4"):
                    cost = tokens_used * 0.00003   # $0.03 per 1K tokens
                else:
                    cost = 0.0

                elapsed_time = time.time() - start_time
                # Only print on success
                if attempt == 0:
                    print(f"  ✅ GPT 답변 생성: {elapsed_time:.2f}초, {tokens_used} 토큰, ${cost:.4f}")
                else:
                    print(f"  ✅ GPT 답변 생성 (retry {attempt}): {elapsed_time:.2f}초, {tokens_used} 토큰, ${cost:.4f}")

                return answer, tokens_used, cost

            except Exception as e:
                last_error = e
                error_msg = str(e).lower()
                error_type = type(e).__name__

                # Print detailed error info
                if attempt < max_retries - 1:
                    print(f"  ⚠️ Attempt {attempt + 1}/{max_retries} failed: {error_type}")
                    print(f"     Error message: {str(e)[:100]}")

                # Determine if error is retryable
                is_retryable = False
                wait_time = 2.0 * (attempt + 1)  # Default exponential backoff

                # Connection errors: ALWAYS retry
                if 'connection' in error_msg or 'timeout' in error_msg or 'timed out' in error_msg:
                    is_retryable = True
                    wait_time = 3.0 * (attempt + 1)
                    print(f"     → Connection issue detected, will retry")

                # API errors that should retry
                elif 'apierror' in error_type.lower() or 'api' in error_type.lower():
                    is_retryable = True
                    wait_time = 2.0 * (attempt + 1)
                    print(f"     → API error detected, will retry")

                # Rate limit: longer wait
                elif 'rate limit' in error_msg or '429' in error_msg or 'rate' in error_msg:
                    is_retryable = True
                    wait_time = 10.0 * (attempt + 1)  # Much longer wait for rate limits
                    print(f"     → Rate limit detected, will retry")

                # Server errors (5xx): retry
                elif '500' in error_msg or '502' in error_msg or '503' in error_msg or '504' in error_msg:
                    is_retryable = True
                    wait_time = 5.0 * (attempt + 1)
                    print(f"     → Server error detected, will retry")

                # Network errors
                elif 'network' in error_msg or 'dns' in error_msg or 'unreachable' in error_msg:
                    is_retryable = True
                    wait_time = 4.0 * (attempt + 1)
                    print(f"     → Network error detected, will retry")

                # Authentication errors: DO NOT retry (will fail again)
                elif 'auth' in error_msg or 'unauthorized' in error_msg or '401' in error_msg or 'api key' in error_msg:
                    print(f"     → Authentication error - NOT retrying")
                    raise

                # Invalid request errors: DO NOT retry
                elif 'invalid' in error_msg or '400' in error_msg:
                    print(f"     → Invalid request - NOT retrying")
                    raise

                # Unknown errors: try once more
                else:
                    print(f"     → Unknown error type - will try once more")
                    is_retryable = True

                # Execute retry logic
                if is_retryable and attempt < max_retries - 1:
                    print(f"  🔄 Retrying in {wait_time:.1f}s... ({attempt + 2}/{max_retries})")
                    time.sleep(wait_time)
                    continue
                elif not is_retryable:
                    # Non-retryable error
                    print(f"  ❌ Non-retryable error: {error_type}")
                    raise

        # All retries failed
        print(f"  ❌ All {max_retries} retry attempts failed")
        raise last_error if last_error else Exception("API call failed after all retries")

    def _fallback_extraction(self, question: str, context: str) -> str:
        """GPT API 실패 시 간단한 추출 기반 답변"""

        # 질문 키워드 추출
        question_words = set(question.lower().split())
        question_words -= {'what', 'who', 'when', 'where', 'why', 'how', 'is', 'are', 'the', 'a', 'an', 'was', 'were'}

        # 컨텍스트에서 관련 문장 찾기
        sentences = context.split('.')
        relevant_sentences = []

        for sent in sentences:
            sent_lower = sent.lower()
            # 질문 키워드가 포함된 문장 찾기
            matches = sum(1 for word in question_words if word in sent_lower)
            if matches > 0:
                relevant_sentences.append((matches, sent.strip()))

        # 가장 관련성 높은 문장들 선택
        relevant_sentences.sort(key=lambda x: x[0], reverse=True)
        top_sentences = [sent for _, sent in relevant_sentences[:2]]

        if top_sentences:
            return ". ".join(top_sentences) + "."
        else:
            return "답변을 찾을 수 없습니다."

    def generate_batch_answers(self, qa_pairs: List[Dict[str, Any]]) -> List[GeneratedAnswer]:
        """
        여러 질문에 대한 배치 답변 생성

        Args:
            qa_pairs: [{"question": str, "documents": List[Document]}, ...]

        Returns:
            List[GeneratedAnswer]: 생성된 답변 리스트
        """
        results = []
        total_cost = 0.0

        for i, qa in enumerate(qa_pairs):
            print(f"  [{i+1}/{len(qa_pairs)}] 답변 생성 중...")
            answer = self.generate_answer(qa["question"], qa["documents"])
            results.append(answer)
            total_cost += answer.cost

        print(f"\n총 비용: ${total_cost:.4f}")
        return results


class SimpleAnswerGenerator:
    """GPT 없이 간단한 답변 생성기 (폴백용)"""

    def __init__(self):
        self.model_name = "simple_extractive"

    def generate_answer(self, question: str, documents: List[Document]) -> GeneratedAnswer:
        """규칙 기반 답변 추출"""

        if not documents:
            answer = "검색된 문서가 없습니다."
        else:
            # 모든 문서에서 질문과 관련된 정보 추출
            all_content = " ".join([doc.content for doc in documents])

            # 질문 타입별 처리
            answer = self._extract_by_question_type(question, all_content)

        return GeneratedAnswer(
            question=question,
            answer=answer,
            context_used=documents[0].content[:200] if documents else "",
            model_name=self.model_name,
            num_docs_used=len(documents),
            tokens_used=0,
            cost=0.0
        )

    def _extract_by_question_type(self, question: str, content: str) -> str:
        """질문 타입에 따른 답변 추출"""
        question_lower = question.lower()

        # Who 질문
        if question_lower.startswith("who"):
            # "is a/an" 패턴 찾기
            import re
            pattern = r"([A-Z][a-z]+ [A-Z][a-z]+) (?:is|was) (?:a|an|the) ([^.]+)"
            match = re.search(pattern, content)
            if match:
                return f"{match.group(1)} is {match.group(2)}"

        # What 질문
        elif question_lower.startswith("what"):
            if "band" in question_lower or "group" in question_lower:
                # 밴드 이름 추출
                import re
                pattern = r"(?:vocalist of|member of|singer of|band) ([A-Z][a-zA-Z]+(?:\s+and\s+[A-Z][a-zA-Z]+)?)"
                matches = re.findall(pattern, content)
                if matches:
                    return ", ".join(set(matches))

        # When 질문
        elif question_lower.startswith("when"):
            # 연도 추출
            import re
            years = re.findall(r'\b(19\d{2}|20\d{2})\b', content)
            if years:
                return years[0]

        # Where 질문
        elif question_lower.startswith("where"):
            # 장소 추출
            import re
            pattern = r"(?:in|at|from) ([A-Z][a-zA-Z]+(?:,? [A-Z][a-zA-Z]+)?)"
            match = re.search(pattern, content)
            if match:
                return match.group(1)

        # 기본: 첫 문장 반환
        sentences = content.split('.')
        if sentences:
            return sentences[0].strip() + "."

        return "답변을 찾을 수 없습니다."


# 사용 예시
if __name__ == "__main__":
    # 환경변수에서 API 키 설정
    # export OPENAI_API_KEY="your-api-key-here"

    # 또는 직접 전달
    # generator = GPTAnswerGenerator(api_key="your-api-key")

    # 샘플 테스트
    from .data_structures import Document, ModalityType

    # 샘플 문서
    docs = [
        Document(
            doc_id="1",
            content="Gary Cherone is an American rock singer and songwriter. He is best known for his work as the lead vocalist of Extreme and Van Halen.",
            modality=ModalityType.TEXT
        ),
        Document(
            doc_id="2",
            content="Van Halen was an American rock band formed in 1972. The band went through several lead singers including David Lee Roth, Sammy Hagar, and Gary Cherone.",
            modality=ModalityType.TEXT
        )
    ]

    # GPT 사용 가능한 경우
    try:
        generator = GPTAnswerGenerator(model="gpt-3.5-turbo")
        question = "What bands was Gary Cherone associated with?"
        answer = generator.generate_answer(question, docs)

        print(f"Question: {question}")
        print(f"Answer: {answer.answer}")
        print(f"Model: {answer.model_name}")
        print(f"Tokens: {answer.tokens_used}")
        print(f"Cost: ${answer.cost:.4f}")
    except (ImportError, ValueError) as e:
        print(f"GPT를 사용할 수 없습니다: {e}")
        print("간단한 추출 방식을 사용합니다.")

        # 폴백: 간단한 추출
        generator = SimpleAnswerGenerator()
        question = "What bands was Gary Cherone associated with?"
        answer = generator.generate_answer(question, docs)

        print(f"Question: {question}")
        print(f"Answer: {answer.answer}")
        print(f"Model: {answer.model_name}")