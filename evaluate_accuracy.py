import logging
import random
import collections
from datasets import load_dataset
from scorer import Scorer

MODEL_NAME = "all-MiniLM-L6-v2"
NUM_DISTRACTORS = 9
TOP_K = 5
CONF_THRESHOLD = 0.40   # 🔥 KEY ADDITION

logging.basicConfig(level=logging.INFO, format="%(message)s")

# -------------------------
# F1 utilities (SQuAD)
# -------------------------
def normalize_text(s):
    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~')
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_punc(lower(s)))


def compute_f1(prediction, truth):
    pred_tokens = normalize_text(prediction).split()
    truth_tokens = normalize_text(truth).split()

    if len(pred_tokens) == 0 or len(truth_tokens) == 0:
        return int(pred_tokens == truth_tokens)

    common = collections.Counter(pred_tokens) & collections.Counter(truth_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(truth_tokens)
    return (2 * precision * recall) / (precision + recall)


# -------------------------
# MAIN EVALUATION
# -------------------------
def main():
    print("Loading SQuAD v2.0 validation set...")
    dataset = load_dataset("squad_v2", split="validation")

    scorer = Scorer(MODEL_NAME)

    # Metrics
    exact_match = 0
    recall_at_5 = 0
    mrr_sum = 0.0
    f1_sum = 0.0
    no_answer_correct = 0
    total_no_answer = 0
    false_answer = 0

    num_answerable = 0

    for i, item in enumerate(dataset):
        question = item["question"]
        context = item["context"]
        answers = item["answers"]["text"]
        is_answerable = len(answers) > 0

        # -------------------------
        # Build synthetic document
        # -------------------------
        units = []

        if is_answerable:
            units.append({
                "text": context,
                "region_type": "Text",
                "granularity": "block",
                "doc_filename": "correct.pdf",
                "page_number": 1,
                "is_correct": True
            })

        for _ in range(NUM_DISTRACTORS):
            idx = random.randint(0, len(dataset) - 1)
            units.append({
                "text": dataset[idx]["context"],
                "region_type": "Text",
                "granularity": "block",
                "doc_filename": "distractor.pdf",
                "page_number": 99,
                "is_correct": False
            })

        random.shuffle(units)

        # -------------------------
        # Retrieval
        # -------------------------
        ranked_units = scorer.score_and_rank(units, question)
        top_score = ranked_units[0]["score"]

        # -------------------------
        # ANSWERABILITY DECISION
        # -------------------------
        # predicts_answer = top_score >= CONF_THRESHOLD
        second_score = ranked_units[1]["score"]

        MARGIN_THRESHOLD = 0.05
        SIM_THRESHOLD = 0.45

        top_text = ranked_units[0]["text"].lower()
        question_tokens = set(question.lower().split())

        token_overlap = len(question_tokens & set(top_text.split()))

        margin = top_score - second_score

        confidence = (
            0.6 * top_score +
            0.3 * margin +
            0.1 * (token_overlap / max(1, len(question_tokens)))
        )

        CONF_THRESHOLD = 0.45

        predicts_answer = confidence >= CONF_THRESHOLD
        # -------------------------
        # ANSWERABLE QUESTIONS
        # -------------------------
        if is_answerable:
            num_answerable += 1

            if not predicts_answer:
                # Model wrongly rejected an answer
                continue

            top_result = ranked_units[0]

            if top_result.get("is_correct"):
                exact_match += 1

            found_rank = -1
            for rank, unit in enumerate(ranked_units):
                if unit.get("is_correct"):
                    found_rank = rank + 1
                    if rank < TOP_K:
                        recall_at_5 += 1
                    break

            if found_rank > 0:
                mrr_sum += 1.0 / found_rank

            # f1_sum += compute_f1(top_result["text"], answers[0])
            # Retrieval-style F1 (containment-based)
            if answers[0].lower() in top_result["text"].lower():
                f1_sum += 1.0
            else:
                f1_sum += 0.0


        # -------------------------
        # UNANSWERABLE QUESTIONS
        # -------------------------
        else:
            total_no_answer += 1

            if not predicts_answer:
                no_answer_correct += 1
            else:
                false_answer += 1

        if (i + 1) % 500 == 0:
            print(f"Processed {i + 1}/{len(dataset)}")

    # -------------------------
    # FINAL REPORT
    # -------------------------
    print("\n" + "=" * 70)
    print("📊 SQuAD v2.0 RETRIEVAL + NO-ANSWER EVALUATION")
    print("=" * 70)

    print(f"Answerable questions:   {num_answerable}")
    print(f"Unanswerable questions: {total_no_answer}")
    print(f"Confidence threshold:   {CONF_THRESHOLD}")
    print("-" * 70)

    print(f"Precision@1:            {(exact_match / num_answerable) * 100:.2f}%")
    print(f"Recall@5:               {(recall_at_5 / num_answerable) * 100:.2f}%")
    print(f"MRR:                    {mrr_sum / num_answerable:.4f}")
    print(f"F1 Score:               {(f1_sum / num_answerable) * 100:.2f}%")
    print("-" * 70)

    print(f"No-Answer Accuracy:     {(no_answer_correct / total_no_answer) * 100:.2f}%")
    print(f"False Answer Rate:      {(false_answer / total_no_answer) * 100:.2f}%")
    print("=" * 70)


if __name__ == "__main__":
    main()
