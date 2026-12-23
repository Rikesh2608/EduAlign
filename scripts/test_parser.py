import json
import re


def _finalize_question(q):
    """Recover single-line missing options between consecutive labels and finalize."""
    option_lines = q["option_lines"]
    recovered = []
    labels = "ABCDE"

    for i in range(1, len(labels) - 1):
        prev_opt, curr_opt, next_opt = labels[i - 1], labels[i], labels[i + 1]
        if (
            curr_opt not in option_lines
            and prev_opt in option_lines
            and next_opt in option_lines
            and len(option_lines[prev_opt]) == 2
        ):
            option_lines[curr_opt] = [option_lines[prev_opt].pop()]
            recovered.append(curr_opt)

    options = {k: " ".join(option_lines[k]) for k in labels if k in option_lines}
    missing = [k for k in labels if k not in options]

    result = {
        "question_number": q["question_number"],
        "question_text": "\n".join(q["question_lines"]),
        "options": options,
        "missing_options": missing,
    }
    if recovered:
        result["recovered_options"] = recovered
    return result


OPTION_START_RE = re.compile(r"^(?:\(([A-E])\)|\(?([A-E])(?=\())\s*(.*)")
OPTION_SPLIT_RE = re.compile(r"\s+(?=\(?[A-E](?:\)|\())")
NEXT_COL_OPTION = {"A": "B", "C": "D"}


def parse_questions(lines):
    """Segment OCR text lines into structured question and option records."""
    questions = []
    current_question = None
    current_option = None

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        q_match = re.match(r"^(\d{1,3})\.\s+(.*)", line)
        if q_match:
            q_num = int(q_match.group(1))
            is_new_question = (
                current_question is None
                or len(current_question["option_lines"]) > 0
                or q_num == current_question["question_number"] + 1
            )
            if is_new_question:
                if current_question is not None:
                    questions.append(_finalize_question(current_question))
                current_question = {
                    "question_number": q_num,
                    "question_lines": [q_match.group(2).strip()],
                    "option_lines": {},
                }
                current_option = None
                continue

        if current_question is None:
            continue

        if current_option is not None or OPTION_START_RE.match(line):
            sub_lines = OPTION_SPLIT_RE.split(line)
        else:
            sub_lines = [line]

        for sub_line in sub_lines:
            opt_match = OPTION_START_RE.match(sub_line)
            if opt_match:
                current_option = opt_match.group(1) or opt_match.group(2)
                opt_text = opt_match.group(3).strip()

                # Handle 2-column option row where right-side label (B or D) was occluded
                if current_option in NEXT_COL_OPTION and "    " in opt_text:
                    left_text, right_text = opt_text.split("    ", 1)
                    current_question["option_lines"][current_option] = [left_text.strip()]
                    current_option = NEXT_COL_OPTION[current_option]
                    current_question["option_lines"][current_option] = [right_text.strip()]
                else:
                    current_question["option_lines"][current_option] = [opt_text]
            elif current_option is not None:
                current_question["option_lines"][current_option].append(sub_line)
            else:
                current_question["question_lines"].append(sub_line)

    if current_question is not None:
        questions.append(_finalize_question(current_question))

    return questions


sample_lines_p70 = [
    "131. Which of the following is incorrectly paired?",
    "Gopala Nayak    Dindugal",
    "(ii) Dhoondaji Wagh    Madurai",
    "(iii) Marudhupandyas Ettayapuram",
    "(iv)I Pulithevan    Nerkattanseval",
    "(A) (i) and (ii) only",
    "(ii) and (iii) only",
    "(C) (iii) and (iv) only",
    "(D) (iv) only",
    "(E) Answer not known",
]

sample_lines_p5 = [
    "8. Fill in the blanks using the correct words given in the options.",
    "Children like to    crispy snacks. But the author in",
    "seventeen oranges was very fond of    oranges.",
    "Eventually, he was forced to    all the",
    "including",
    "1. eating",
    "2. swallow",
    "3. munch",
    "4. pips",
    "5. chunks",
    "(A) 21453    (B) 23154",
    "(C) 13245    31254",
    "(E) Answer not known",
    "9. Which of the following statements are true about Jawaharlal",
    "Nehru?",
    '(i) He wrote the book "Glimpses of Indian History".',
    "(ii) He was the First Prime Minister of India.",
    "(iii) He is considered to be the architect of the modern Indian",
    "Nation-state.",
    "(A(i) only",
    "(ii) and (iii) only",
    "(C) (i) and (ii) only",
    "D(i) and (iii) only",
    "(E) Answer not known",
]

print("=== Page 70 ===")
print(json.dumps(parse_questions(sample_lines_p70), indent=2))
print("\n=== Page 5 ===")
print(json.dumps(parse_questions(sample_lines_p5), indent=2))


