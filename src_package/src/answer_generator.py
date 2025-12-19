#!/usr/bin/env python3
"""
답변 생성 모듈
SETR 논문과 동일하게 검색된 문서를 기반으로 답변 생성
"""

from typing import List, Dict, Any
from dataclasses import dataclass
import json
from pathlib import Path

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    print("⚠️ transformers 라이브러리가 없습니다. 더미 생성기를 사용합니다.")

from .data_structures import Document

@dataclass
class GeneratedAnswer:
    """생성된 답변"""
    question: str
    answer: str
    context_used: str
    model_name: str
    num_docs_used: int

class AnswerGenerator:
    """RAG 답변 생성기"""

    def __init__(self, model_name: str = "meta-llama/Llama-3.1-8B-Instruct"):
        """
        Args:
            model_name: 사용할 생성 모델 (기본값: Llama-3.1-8B)
        """
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if HAS_TRANSFORMERS:
            try:
                print(f"🔧 {model_name} 로딩 중...")
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    device_map="auto"
                )
                print(f"✅ 모델 로딩 완료 (device: {self.device})")
            except Exception as e:
                print(f"⚠️ 모델 로딩 실패: {e}")
                self.model = None
                self.tokenizer = None
        else:
            self.model = None
            self.tokenizer = None

    def generate_answer(self, question: str, documents: List[Document]) -> GeneratedAnswer:
        """
        검색된 문서를 기반으로 답변 생성

        Args:
            question: 사용자 질문
            documents: 검색된 문서 리스트

        Returns:
            GeneratedAnswer: 생성된 답변
        """

        # 컨텍스트 생성 (검색된 문서들을 하나로 합침)
        context = self._create_context(documents)

        # 실제 모델이 있으면 생성
        if self.model and self.tokenizer:
            answer = self._generate_with_model(question, context)
        else:
            # 모델이 없으면 간단한 추출 기반 답변
            answer = self._generate_extractive(question, context)

        return GeneratedAnswer(
            question=question,
            answer=answer,
            context_used=context[:500] + "..." if len(context) > 500 else context,
            model_name=self.model_name if self.model else "extractive",
            num_docs_used=len(documents)
        )

    def _create_context(self, documents: List[Document]) -> str:
        """문서 리스트를 하나의 컨텍스트 문자열로 변환"""
        context_parts = []

        for i, doc in enumerate(documents, 1):
            # 각 문서를 번호를 붙여서 추가
            context_parts.append(f"[{i}] {doc.content}")

        return "\n\n".join(context_parts)

    def _generate_with_model(self, question: str, context: str) -> str:
        """실제 모델로 답변 생성"""

        # RAG 프롬프트 (SETR 논문 스타일)
        prompt = f"""Based on the following context, answer the question.

Context:
{context}

Question: {question}

Answer:"""

        # 토크나이징
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = inputs.to(self.device)

        # 생성
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # 디코딩
        answer = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

        return answer.strip()

    def _generate_extractive(self, question: str, context: str) -> str:
        """모델 없이 간단한 추출 기반 답변 생성"""

        # 질문 키워드 추출
        question_words = set(question.lower().split())
        question_words -= {'what', 'who', 'when', 'where', 'why', 'how', 'is', 'are', 'the', 'a', 'an'}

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

class SimpleAnswerGenerator:
    """간단한 답변 생성기 (모델 없이)"""

    def __init__(self):
        self.model_name = "simple_extractive"

    def generate_answer(self, question: str, documents: List[Document]) -> GeneratedAnswer:
        """간단한 규칙 기반 답변 생성"""

        if not documents:
            answer = "검색된 문서가 없습니다."
        else:
            # 첫 번째 문서의 첫 몇 문장을 답변으로 사용
            first_doc = documents[0].content
            sentences = first_doc.split('.')[:2]
            answer = ". ".join(sentences) + "." if sentences else first_doc[:200]

        return GeneratedAnswer(
            question=question,
            answer=answer,
            context_used=documents[0].content[:200] if documents else "",
            model_name=self.model_name,
            num_docs_used=len(documents)
        )

def evaluate_answer(generated: GeneratedAnswer, ground_truth: str) -> Dict[str, float]:
    """
    생성된 답변 평가

    Args:
        generated: 생성된 답변
        ground_truth: 정답

    Returns:
        평가 메트릭
    """
    metrics = {}

    # 1. Exact Match (EM)
    metrics['exact_match'] = 1.0 if generated.answer.strip().lower() == ground_truth.strip().lower() else 0.0

    # 2. F1 Score (단어 레벨)
    pred_words = set(generated.answer.lower().split())
    truth_words = set(ground_truth.lower().split())

    if pred_words and truth_words:
        overlap = pred_words & truth_words
        precision = len(overlap) / len(pred_words)
        recall = len(overlap) / len(truth_words)

        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
    else:
        f1 = 0.0

    metrics['f1_score'] = f1
    metrics['precision'] = precision if 'precision' in locals() else 0.0
    metrics['recall'] = recall if 'recall' in locals() else 0.0

    # 3. 답변 길이
    metrics['answer_length'] = len(generated.answer.split())

    return metrics

# 사용 예시
if __name__ == "__main__":
    # 테스트
    from data_structures import Document, ModalityType

    # 샘플 문서
    docs = [
        Document(
            doc_id="1",
            content="Gary Cherone is an American rock singer and songwriter. He is known for his work as the lead vocalist of Extreme and Van Halen.",
            modality=ModalityType.TEXT
        ),
        Document(
            doc_id="2",
            content="Van Halen was an American rock band formed in 1972. The band went through several lead singers including David Lee Roth, Sammy Hagar, and Gary Cherone.",
            modality=ModalityType.TEXT
        )
    ]

    # 답변 생성
    generator = SimpleAnswerGenerator()  # 또는 AnswerGenerator() (모델 있을 때)

    question = "Who was Gary Cherone?"
    answer = generator.generate_answer(question, docs)

    print(f"Question: {question}")
    print(f"Answer: {answer.answer}")
    print(f"Docs used: {answer.num_docs_used}")
    print(f"Model: {answer.model_name}")