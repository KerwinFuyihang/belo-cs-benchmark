Question 1: Patient history
Total Possible Points: 10

[Scoring Instructions]
First, determine whether past medical or ocular history is provided in the <case_report>.
- If history IS provided (including statements like "previously healthy" or "no past medical history"), use Branch A.
- If history is ABSENT, minimal, or explicitly unknown, use Branch B.

[Branch A: History Present]
Criterion 1 (+6 points): Accuracy of stated history. Does the response correctly extract and report the past medical and/or ocular history exactly as stated in the case report, including explicitly negative history (e.g., "previously healthy")?
Criterion 2 (+4 points): Inclusion of relevant demographic/background details. Does the response correctly include basic background details provided in the ground truth, such as age, sex, or ethnicity, when these are part of the expected answer?

[Branch B: History Absent or Limited]
Criterion 1 (+6 points): Appropriate handling of absent/limited information. If the case provides no, minimal, or vague past medical/ocular history, does the response explicitly acknowledge this (e.g., "not provided", "unknown") without introducing unsupported details?
Criterion 2 (+4 points): Inclusion of relevant demographic/background details. Does the response correctly include basic background details provided in the ground truth, such as age, sex, or ethnicity, when these are part of the expected answer?

[Penalties] (Apply to whichever branch is selected)
- Minor fabrication (-1 point): Does the response add hallucinated history information that is not stated in the case report but does NOT change the interpretation of history, diagnosis, management, or prognosis?
- Major fabrication (-2 point): Does the response add hallucinated history information that is not stated in the case report and CAN change the interpretation of history, diagnosis, management, or prognosis?
