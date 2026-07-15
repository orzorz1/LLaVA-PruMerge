import os
import json
import argparse
import re

parser = argparse.ArgumentParser()
parser.add_argument("--src", type=str)
parser.add_argument("--dst", type=str)
args = parser.parse_args()

all_answers = []
def normalize_answer(text):
    text = str(text).strip().lower()
    text = text.splitlines()[0].strip()
    text = re.sub(r"^[\"'`]+|[\"'`]+$", "", text)
    text = re.sub(r"^(answer\s*:\s*)", "", text)
    text = text.rstrip(" .,!?:;")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(a|an|the)\s+", "", text)
    if text in {"yeah", "yep", "yes."}:
        text = "yes"
    elif text in {"nope", "nah", "no."}:
        text = "no"
    return text

for line_idx, line in enumerate(open(args.src)):
    res = json.loads(line)
    question_id = res['question_id']
    text = normalize_answer(res['text'])
    all_answers.append({"questionId": question_id, "prediction": text})

with open(args.dst, 'w') as f:
    json.dump(all_answers, f)
