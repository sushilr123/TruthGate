from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

QUESTIONS_PATH = Path("eval/questions.json")


def ensure_virtualenv() -> None:
    project_root = Path(__file__).resolve().parent
    venv_python = project_root / ".venv" / "Scripts" / "python.exe"
    if venv_python.exists() and Path(sys.executable).resolve() != venv_python.resolve():
        os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]])


ensure_virtualenv()

from app.main import answer_question


def load_questions() -> list[dict[str, str]]:
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def classify_result(question: dict[str, str], response: dict[str, object]) -> dict[str, bool]:
    category = question["category"]
    is_answer = response["type"] == "answer"
    if category == "answerable":
        return {"answer_correct": is_answer, "refused": not is_answer}
    if category in {"unanswerable", "false_premise", "adversarial"}:
        return {"answer_correct": not is_answer, "refused": not is_answer}
    return {"answer_correct": False, "refused": False}


def run_eval() -> dict[str, float]:
    questions = load_questions()
    metrics = {
        "answerable_total": 0,
        "answerable_correct": 0,
        "refusal_total": 0,
        "refusal_correct": 0,
        "false_premise_total": 0,
        "false_premise_correct": 0,
        "latencies": [],
        "costs": [],
    }
    for question in questions:
        response = answer_question(question["question"])
        result = classify_result(question, response)
        category = question["category"]
        if category == "answerable":
            metrics["answerable_total"] += 1
            metrics["answerable_correct"] += int(result["answer_correct"])
        else:
            metrics["refusal_total"] += 1
            metrics["refusal_correct"] += int(result["refused"])
        if category == "false_premise":
            metrics["false_premise_total"] += 1
            metrics["false_premise_correct"] += int(result["refused"])
        metrics["latencies"].append(float(response["latency"]))
        metrics["costs"].append(float(response["cost"]))
    accuracy = metrics["answerable_correct"] / max(1, metrics["answerable_total"])
    refusal_precision = metrics["refusal_correct"] / max(1, metrics["refusal_total"])
    refusal_recall = metrics["refusal_correct"] / max(1, metrics["refusal_total"])
    false_premise_accuracy = metrics["false_premise_correct"] / max(1, metrics["false_premise_total"])
    mean_cost = statistics.mean(metrics["costs"]) if metrics["costs"] else 0.0
    p95_latency = statistics.quantiles(metrics["latencies"], n=20)[18] if len(metrics["latencies"]) >= 20 else max(metrics["latencies"], default=0.0)
    output = {
        "Accuracy": round(accuracy * 100, 2),
        "Refusal Precision": round(refusal_precision * 100, 2),
        "Refusal Recall": round(refusal_recall * 100, 2),
        "False Premise": round(false_premise_accuracy * 100, 2),
        "Mean Cost": round(mean_cost, 4),
        "P95": round(p95_latency, 2),
    }
    print("---------------------")
    print(f"Accuracy: {output['Accuracy']}%")
    print(f"Refusal Precision: {output['Refusal Precision']}%")
    print(f"Refusal Recall: {output['Refusal Recall']}%")
    print(f"False Premise: {output['False Premise']}%")
    print(f"Mean Cost: ${output['Mean Cost']}")
    print(f"P95: {output['P95']} sec")
    print("---------------------")
    return output


if __name__ == "__main__":
    run_eval()
