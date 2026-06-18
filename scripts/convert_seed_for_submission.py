import argparse
import json
import re


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation-file", type=str)
    parser.add_argument("--result-file", type=str)
    parser.add_argument("--result-upload-file", type=str)
    return parser.parse_args()


def normalize_prediction(text):
    if text is None:
        return ""
    t = str(text).strip()
    if t in {"A", "B", "C", "D"}:
        return t
    match = re.search(r"\b([ABCD])\b", t.upper())
    return match.group(1) if match else t


def index_results(result_file):
    results = {}
    for line in open(result_file):
        row = json.loads(line)
        qid = row["question_id"]
        results[qid] = row
        results[str(qid)] = row
        try:
            results[int(qid)] = row
        except (TypeError, ValueError):
            pass
    return results


def lookup_result(results, question_id):
    row = results.get(question_id)
    if row is not None:
        return row
    row = results.get(str(question_id))
    if row is not None:
        return row
    try:
        return results.get(int(question_id))
    except (TypeError, ValueError):
        return None


def eval_single(results, eval_only_type=None):
    type_counts = {}
    correct_counts = {}
    for question_data in data["questions"]:
        if eval_only_type is not None and question_data["data_type"] != eval_only_type:
            continue
        data_type = question_data["question_type_id"]
        type_counts[data_type] = type_counts.get(data_type, 0) + 1

        row = lookup_result(results, question_data["question_id"])
        if row is None:
            continue

        pred = normalize_prediction(row.get("text", ""))
        if pred == question_data["answer"]:
            correct_counts[data_type] = correct_counts.get(data_type, 0) + 1

    total_count = 0
    total_correct = 0
    for data_type in sorted(type_counts.keys()):
        correct = correct_counts.get(data_type, 0)
        accuracy = correct / type_counts[data_type] * 100
        if eval_only_type is None:
            print(f"{ques_type_id_to_name[data_type]}: {accuracy:.2f}%")

        total_count += type_counts[data_type]
        total_correct += correct

    total_accuracy = total_correct / total_count * 100 if total_count else 0.0
    if eval_only_type is None:
        print(f"Total accuracy: {total_accuracy:.2f}% ({total_correct}/{total_count})")
    else:
        print(f"{eval_only_type} accuracy: {total_accuracy:.2f}% ({total_correct}/{total_count})")

    return total_correct, total_count


if __name__ == "__main__":
    args = get_args()
    data = json.load(open(args.annotation_file))
    ques_type_id_to_name = {id: n for n, id in data["question_type"].items()}

    results = index_results(args.result_file)
    eval_single(results)
    eval_single(results, eval_only_type="image")
    eval_single(results, eval_only_type="video")

    with open(args.result_upload_file, "w") as fp:
        for question in data["questions"]:
            qid = question["question_id"]
            row = lookup_result(results, qid)
            if row is None:
                prediction = ""
            else:
                prediction = normalize_prediction(row.get("text", ""))
            fp.write(
                json.dumps(
                    {
                        "question_id": qid,
                        "prediction": prediction,
                    }
                )
                + "\n"
            )
