"""
Data Loaders for QReCC and ChartQA datasets
Converts raw dataset files to standardized Document objects
"""

import json
import os
import io
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import numpy as np
from PIL import Image
import hashlib
# from datasets import load_from_disk  # Optional dependency
from loguru import logger

from .data_structures import Document, ModalityType, Conversation, ConversationTurn, IRI


class QReCCDataLoader:
    """
    Load QReCC (Question Rewriting in Conversational Context) dataset
    Convert conversation data to Document objects for retrieval
    """

    def __init__(self, dataset_path: str = "./datasets/qrecc"):
        self.dataset_path = Path(dataset_path)
        logger.info(f"Initializing QReCC Data Loader from {dataset_path}")

    def load_conversations(self, split: str = "train", max_conversations: Optional[int] = None) -> List[Conversation]:
        """
        Load QReCC conversations

        Args:
            split: Dataset split ("train" or "test")
            max_conversations: Maximum number of conversations to load

        Returns:
            List of Conversation objects
        """
        file_path = self.dataset_path / f"qrecc_{split}.json"

        if not file_path.exists():
            raise FileNotFoundError(f"QReCC file not found: {file_path}")

        logger.info(f"Loading QReCC {split} data from {file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Group by conversation
        conversations_dict = {}
        for item in data:
            conv_id = item["Conversation_no"]
            if conv_id not in conversations_dict:
                conversations_dict[conv_id] = []
            conversations_dict[conv_id].append(item)

        conversations = []
        for conv_id, turns_data in conversations_dict.items():
            # Sort by turn number
            turns_data.sort(key=lambda x: x["Turn_no"])

            # Create conversation turns
            turns = []
            for turn_data in turns_data:
                turn = ConversationTurn(
                    turn_id=turn_data["Turn_no"],
                    query=turn_data["Question"],
                    response=turn_data["Answer"],
                    retrieved_documents=[],  # Will be populated during retrieval
                    iri=None  # Will be extracted during processing
                )
                turns.append(turn)

            conversation = Conversation(
                conversation_id=str(conv_id),
                turns=turns,
                metadata={
                    "source": "qrecc",
                    "split": split,
                    "num_turns": len(turns)
                }
            )
            conversations.append(conversation)

            if max_conversations and len(conversations) >= max_conversations:
                break

        logger.info(f"Loaded {len(conversations)} conversations with {sum(len(c.turns) for c in conversations)} total turns")
        return conversations

    def create_corpus_from_conversations(self, conversations: List[Conversation]) -> List[Document]:
        """
        Create a searchable corpus from conversation data
        Uses Answer content as searchable documents

        Args:
            conversations: List of conversations

        Returns:
            List of Document objects for indexing
        """
        documents = []
        doc_id_counter = 0

        for conversation in conversations:
            for turn in conversation.turns:
                # Create document from answer content
                doc = Document(
                    doc_id=f"qrecc_{conversation.conversation_id}_{turn.turn_id}",
                    content=turn.response,
                    modality=ModalityType.TEXT,
                    metadata={
                        "conversation_id": conversation.conversation_id,
                        "turn_id": turn.turn_id,
                        "question": turn.query,
                        "source": "qrecc",
                        "answer_url": turn_data.get("Answer_URL", "") if "turn_data" in locals() else ""
                    }
                )
                documents.append(doc)
                doc_id_counter += 1

        logger.info(f"Created corpus with {len(documents)} documents from conversations")
        return documents

    def get_evaluation_pairs(self, conversations: List[Conversation]) -> List[Tuple[str, IRI, str]]:
        """
        Get query-answer pairs for evaluation

        Args:
            conversations: List of conversations

        Returns:
            List of tuples: (query, iri, expected_answer)
        """
        eval_pairs = []

        for conversation in conversations:
            for i, turn in enumerate(conversation.turns):
                # Get conversation history
                history_queries = [t.query for t in conversation.turns[:i]]

                # For now, create a simple IRI (will be improved with actual IRI extractor)
                iri = IRI(
                    entities=[],  # Will be populated by IRI extractor
                    attributes=[],
                    operations=["answer"],
                    temporal_context=None,
                    required_modalities=["text"]
                )

                eval_pairs.append((
                    turn.query,
                    iri,
                    turn.response
                ))

        return eval_pairs


class ChartQADataLoader:
    """
    Load ChartQA dataset
    Convert chart images and questions to Document objects
    """

    def __init__(self, dataset_path: str = "./datasets/chartqa"):
        self.dataset_path = Path(dataset_path)
        logger.info(f"Initializing ChartQA Data Loader from {dataset_path}")

    def load_dataset(self, split: str = "train", max_samples: Optional[int] = None) -> List[Tuple[Document, str, str]]:
        """
        Load ChartQA dataset

        Args:
            split: Dataset split ("train", "val", or "test")
            max_samples: Maximum number of samples to load

        Returns:
            List of tuples: (image_document, question, answer)
        """
        try:
            # Try to load using datasets library if available
            try:
                from datasets import load_from_disk
                dataset = load_from_disk(str(self.dataset_path))
                data = dataset[split]
            except ImportError:
                logger.warning("datasets library not available, skipping ChartQA loading")
                return []
        except Exception as e:
            logger.error(f"Failed to load ChartQA dataset: {e}")
            return []

        logger.info(f"Loading ChartQA {split} data: {len(data)} samples")

        samples = []

        for i, item in enumerate(data):
            try:
                # Convert image bytes to PIL Image
                image_bytes = item['image']
                image = Image.open(io.BytesIO(image_bytes))

                # Create document from image
                doc = Document(
                    doc_id=f"chartqa_{split}_{i}",
                    content=image,  # Store PIL Image directly
                    modality=ModalityType.CHART,
                    metadata={
                        "imgname": item.get('imgname', f"chart_{i}"),
                        "type": item.get('type', 'unknown'),
                        "source": "chartqa",
                        "split": split
                    }
                )

                samples.append((doc, item['query'], item['label']))

                if max_samples and len(samples) >= max_samples:
                    break

            except Exception as e:
                logger.warning(f"Failed to process ChartQA item {i}: {e}")
                continue

        logger.info(f"Successfully loaded {len(samples)} ChartQA samples")
        return samples

    def create_text_corpus_from_qa(self, qa_samples: List[Tuple[Document, str, str]]) -> List[Document]:
        """
        Create text corpus from ChartQA questions and answers for text-based retrieval

        Args:
            qa_samples: List of (image_doc, question, answer) tuples

        Returns:
            List of text Document objects
        """
        text_documents = []

        for i, (img_doc, question, answer) in enumerate(qa_samples):
            # Create text document combining question and answer
            text_content = f"Question: {question}\nAnswer: {answer}"

            doc = Document(
                doc_id=f"chartqa_text_{img_doc.doc_id}",
                content=text_content,
                modality=ModalityType.TEXT,
                metadata={
                    **img_doc.metadata,
                    "original_image_doc_id": img_doc.doc_id,
                    "question": question,
                    "answer": answer
                }
            )
            text_documents.append(doc)

        logger.info(f"Created {len(text_documents)} text documents from ChartQA data")
        return text_documents


class UnifiedDataManager:
    """
    Unified manager for both QReCC and ChartQA datasets
    """

    def __init__(self, qrecc_path: str = "./datasets/qrecc", chartqa_path: str = "./datasets/chartqa"):
        self.qrecc_loader = QReCCDataLoader(qrecc_path)
        self.chartqa_loader = ChartQADataLoader(chartqa_path)
        logger.info("Unified Data Manager initialized")

    def load_mixed_corpus(
        self,
        qrecc_conversations: int = 100,
        chartqa_samples: int = 100
    ) -> Tuple[List[Document], List[Tuple[str, str]]]:
        """
        Load a mixed corpus from both datasets for testing

        Args:
            qrecc_conversations: Number of QReCC conversations to load
            chartqa_samples: Number of ChartQA samples to load

        Returns:
            Tuple of (all_documents, evaluation_pairs)
        """
        all_documents = []
        eval_pairs = []

        # Load QReCC data
        try:
            conversations = self.qrecc_loader.load_conversations(
                split="train",
                max_conversations=qrecc_conversations
            )
            qrecc_docs = self.qrecc_loader.create_corpus_from_conversations(conversations)
            all_documents.extend(qrecc_docs)

            # Get some evaluation pairs from QReCC
            qrecc_eval = self.qrecc_loader.get_evaluation_pairs(conversations[:10])  # First 10 for eval
            for query, iri, answer in qrecc_eval:
                eval_pairs.append((query, answer))

        except Exception as e:
            logger.warning(f"Failed to load QReCC data: {e}")

        # Load ChartQA data
        try:
            chartqa_samples_data = self.chartqa_loader.load_dataset(
                split="val",  # Use validation set for testing
                max_samples=chartqa_samples
            )

            # Add image documents
            for img_doc, question, answer in chartqa_samples_data:
                all_documents.append(img_doc)
                eval_pairs.append((question, answer))

            # Add text documents from ChartQA
            text_docs = self.chartqa_loader.create_text_corpus_from_qa(chartqa_samples_data)
            all_documents.extend(text_docs)

        except Exception as e:
            logger.warning(f"Failed to load ChartQA data: {e}")

        logger.info(f"Loaded unified corpus: {len(all_documents)} documents, {len(eval_pairs)} eval pairs")
        return all_documents, eval_pairs

    def get_sample_for_testing(self) -> Tuple[List[Document], str, IRI]:
        """
        Get a small sample for initial testing

        Returns:
            Tuple of (documents, test_query, test_iri)
        """
        try:
            # Load a few conversations
            conversations = self.qrecc_loader.load_conversations(split="train", max_conversations=5)
            documents = self.qrecc_loader.create_corpus_from_conversations(conversations)

            # Get first query from first conversation
            if conversations and conversations[0].turns:
                first_turn = conversations[0].turns[0]
                test_query = first_turn.query

                # Create a simple test IRI
                test_iri = IRI(
                    entities=["Gary Cherone"],  # From the sample data we saw
                    attributes=["singer", "vocalist"],
                    operations=["information"],
                    temporal_context=None,
                    required_modalities=["text"]
                )

                return documents, test_query, test_iri

        except Exception as e:
            logger.error(f"Failed to get sample for testing: {e}")

        # Fallback: create minimal test data
        test_doc = Document(
            doc_id="test_1",
            content="Gary Francis Caine Cherone is an American rock singer and songwriter.",
            modality=ModalityType.TEXT,
            metadata={"source": "test"}
        )

        test_iri = IRI(
            entities=["Gary Cherone"],
            attributes=["singer"],
            operations=["information"],
            temporal_context=None,
            required_modalities=["text"]
        )

        return [test_doc], "What can you tell me about Gary Cherone?", test_iri