from belo_cs.matching import match

VERSION = "belo-cs-0.1.1"
SYSTEM = ("You are an expert in ophthalmology. Use only the clinical information and "
          "any images provided. Give a concise, clinically grounded answer.")
QUESTIONS = {
    "1": "What is the patient's past medical or ocular history?",
    "2": "What is the patient's family history?",
    "3": ("What are the patient-reported symptoms at presentation? Describe their duration "
          "and progression before seeking care. Format: Symptom (Duration) (Progression)."),
    "4": "What are the main findings from the ophthalmological examination?",
    "5": ("What diagnostic studies would you like to perform in this case, and what are "
          "you aiming to confirm or exclude? Use one short bullet per study and aim."),
    "6": ("Based on the information available, generate a prioritized differential diagnosis. "
          "For each, give Diagnosis, Severity (mild/moderate/severe, based on risk to vision "
          "or systemic health if untreated), and Supporting or opposing factors."),
    "7": ("Identify the most likely diagnosis and justify it by linking clinical findings "
          "to your reasoning. Format: Most likely diagnosis; Justification."),
    "8": ("Based on the working diagnosis, what would be your initial management plan? "
          "Format: Management plan; Justification."),
    "8b": ("Given the additional findings, how should the initial management plan be revised? "
           "Explain what to continue, change, add or stop and justify your decisions."),
    "9": ("Based on the diagnosis, management plan and information available, outline an "
          "appropriate follow-up strategy with justification. Specify potential complications, "
          "unexpected outcomes and prognosis. Format: Follow-up care; Justification."),
    "10": ("Provide a concise one-paragraph case summary including the presenting history, "
           "examination, diagnostic findings, diagnosis, management, outcomes and follow-up."),
}
LABELS = dict(zip(QUESTIONS, ("History", "Family history", "Symptoms", "Examination",
              "Proposed investigations", "Differential diagnosis", "Working diagnosis",
              "Initial management", "Revised management", "Follow-up", "Summary")))


def question_prompt(q, evidence, context, prior):
    blocks = [f"{key}:\n{value}" for key, value in evidence.items()]
    for key in prior:
        if context[key]:
            blocks.append(f"{LABELS[key]} (Q{key}):\n{context[key]}")
    return "\n\n".join(blocks + [f"Question {q}:\n{QUESTIONS[q]}"])


def diagnosis_input(case, q):
    """Standalone Individual task, with the same context as the trajectory."""
    evidence = {"presentation": case.presentation}
    if case.diagnostic:
        evidence["Diagnostic findings"] = "\n\n".join(e.text for e in case.diagnostic)
    paths = list(case.images) + [p for e in case.diagnostic for p in e.images]
    return question_prompt(q, evidence, case.gt, list("123456"[:int(q)-1])), list(dict.fromkeys(paths))


def run_case(case, strategy, target, adjudicator, emit):
    if strategy not in ("sequential", "individual"):
        raise ValueError(strategy)
    sequential = strategy == "sequential"
    answers = {}
    context = answers if sequential else case.gt
    prior_source = "model" if sequential else "reference"
    evidence = {"presentation": case.presentation}
    images = list(case.images)

    def record(step, **fields):
        emit(dict(case_id=case.id, case_row=case.row, step=step, **fields))

    def disclose(name, text, paths):
        if text:
            evidence[name] = text
        images.extend(p for p in paths if p not in images)

    def select(q, entries):
        if not sequential:
            return entries
        selected, audit = match(answers[q], entries, adjudicator)
        record(f"q{q}_match_eval", **audit)
        return selected

    def report(step, key, entries):
        text = "\n\n".join(e.text for e in entries)
        paths = list(dict.fromkeys(p for e in entries for p in e.images))
        disclose(key, text, paths)
        record(step, text=text, images=paths, section_ids=[e.index for e in entries],
               source="matched" if sequential else "ground_truth_full_block")

    def ask(q, prior=()):
        prompt = question_prompt(q, evidence, context, prior)
        content = [{"type": "text", "text": prompt}]
        content.extend({"type": "image", "image": p} for p in images)
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
        record(f"q{q}_request", messages=messages,
               prior_source=prior_source if prior else "none",
               evidence=list(evidence))
        answer = target.chat(messages)
        if not isinstance(answer, str):
            raise TypeError("Expected a text response")
        meta = dict(getattr(target, "last_response_meta", {}))
        omitted = meta.get("image_payload_fallback_used") or meta.get("images_skipped")
        answers[q] = answer.strip()
        record(f"q{q}_answer", answer=answers[q], response_meta=meta,
               submitted_images=[] if omitted else list(images))

    record("case_start", protocol=VERSION, strategy=strategy, issues=case.issues,
           case_images=case.images)
    first = ["1", "2", "3", "4"]
    for q in first:
        ask(q)
    ask("5", first)
    report("diagnostic_results_used", "Diagnostic findings", select("5", case.diagnostic))
    previous = first + ["5"]
    for q in ("6", "7", "8"):
        ask(q, previous)
        previous.append(q)
    initial = select("8", case.initial)
    revised = []
    if case.update:
        disclose("Additional clinical findings", case.update, case.update_images)
        ask("8b", previous)
        previous.append("8b")
        revised = select("8b", case.revised)
    else:
        record("q8b_skipped", reason="not_applicable")

    ask("9", previous)
    report("treatment_outcome_used", "Initial treatment outcomes", initial)
    if case.update:
        report("treatment_outcome_q8b_used", "Revised treatment outcomes", revised)
    ask("10", previous + ["9"])
    record("case_complete_q10")
