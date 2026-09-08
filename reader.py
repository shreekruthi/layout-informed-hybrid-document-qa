# reader.py — fast direct inference, no pipeline API needed
import logging
import math
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

class Reader:
    def __init__(
        self,
        model_name: str = "deepset/deberta-v3-large-squad2"
    ):
        logging.info(f"Loading reader model: {model_name}")
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            model_name
        )
        self.model.eval()
        self.max_length = 512

    def _predict_single(self, question: str, context: str) -> dict:
        if not context.strip():
            return {"answer": "", "score": 0.0}
        try:
            inputs = self.tokenizer(
                question,
                context,
                max_length=self.max_length,
                truncation="only_second",
                padding=False,          # no padding — faster
                return_tensors="pt"
            )
            with torch.no_grad():
                outputs = self.model(**inputs)

            start_idx = torch.argmax(outputs.start_logits).item()
            end_idx = torch.argmax(outputs.end_logits).item()

            if end_idx < start_idx:
                end_idx = start_idx

            score = (
                outputs.start_logits[0][start_idx] +
                outputs.end_logits[0][end_idx]
            ).item()
            normalized = 1 / (1 + math.exp(-score / 10))

            tokens = inputs["input_ids"][0][start_idx:end_idx + 1]
            answer = self.tokenizer.decode(
                tokens, skip_special_tokens=True
            ).strip()

            return {"answer": answer, "score": normalized}

        except Exception as e:
            logging.warning(f"Reader failed: {e}")
            return {"answer": "", "score": 0.0}

    def answer_multi_passage(
        self,
        query: str,
        refined_sections: list,
        top_k_context: int = 5
    ) -> dict:
        if not refined_sections:
            return {"answer": "", "score": 0.0, "source": None}

        best = {"answer": "", "score": -1.0, "source": None}

        for sec in refined_sections[:top_k_context]:
            context = sec.get("refined_text", "").strip()
            if not context:
                continue

            result = self._predict_single(query, context)
            answer = result.get("answer", "")
            score = result.get("score", 0.0)

            if answer and score > best["score"]:
                best = {
                    "answer": answer,
                    "score": score,
                    "source": {
                        "document": sec.get("doc_filename", ""),
                        "page_number": sec.get("page_number", 0),
                        "section_header": sec.get(
                            "section_header", ""
                        )
                    },
                    "no_answer": score < 0.1
                }

        return best

    def answer(
        self,
        query: str,
        refined_sections: list,
        top_k_context: int = 5
    ) -> dict:
        context = " ".join(
            s["refined_text"]
            for s in refined_sections[:top_k_context]
            if s.get("refined_text", "").strip()
        )
        result = self._predict_single(query, context)
        return {
            "answer": result.get("answer", ""),
            "score": result.get("score", 0.0),
            "source": None,
            "no_answer": result.get("score", 1.0) < 0.1
        }