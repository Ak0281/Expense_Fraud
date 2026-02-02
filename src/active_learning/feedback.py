import os
import json
from datetime import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LABEL_DIR = os.path.join(PROJECT_ROOT, "data", "labels")
LABEL_FILE = os.path.join(LABEL_DIR, "expense_labels.jsonl")

def save_feedback(expense_id: int, label: int, comment: str = ""):
    print("DEBUG: save_feedback CALLED")  # 👈 ADD THIS
    print("DEBUG: PROJECT_ROOT =", PROJECT_ROOT)
    print("DEBUG: LABEL_FILE =", LABEL_FILE)

    os.makedirs(LABEL_DIR, exist_ok=True)

    record = {
        "expense_id": int(expense_id),
        "label": int(label),
        "comment": comment,
        "timestamp": datetime.utcnow().isoformat()
    }

    with open(LABEL_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")

    print(f"DEBUG: Feedback saved for expense_id={expense_id}")




if __name__ == "__main__":
    # Example manual feedback
    save_feedback(
        expense_id=4,
        label=1,
        comment="Unusually high hotel expense"
    )
