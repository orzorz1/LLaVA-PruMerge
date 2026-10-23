"""Utilities for MMMU loading, prompting, parsing, and local evaluation."""

import ast
import json
import math
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageOps


DOMAIN_CAT2SUB_CAT = {
    "Art and Design": ["Art", "Art_Theory", "Design", "Music"],
    "Business": ["Accounting", "Economics", "Finance", "Manage", "Marketing"],
    "Science": ["Biology", "Chemistry", "Geography", "Math", "Physics"],
    "Health and Medicine": [
        "Basic_Medical_Science",
        "Clinical_Medicine",
        "Diagnostics_and_Laboratory_Medicine",
        "Pharmacy",
        "Public_Health",
    ],
    "Humanities and Social Science": ["History", "Literature", "Sociology", "Psychology"],
    "Tech and Engineering": [
        "Agriculture",
        "Architecture_and_Engineering",
        "Computer_Science",
        "Electronics",
        "Energy_and_Power",
        "Materials",
        "Mechanical_Engineering",
    ],
}

CAT_SHORT2LONG = {
    "acc": "Accounting",
    "agri": "Agriculture",
    "arch": "Architecture_and_Engineering",
    "art": "Art",
    "art_theory": "Art_Theory",
    "bas_med": "Basic_Medical_Science",
    "bio": "Biology",
    "chem": "Chemistry",
    "cli_med": "Clinical_Medicine",
    "cs": "Computer_Science",
    "design": "Design",
    "diag_med": "Diagnostics_and_Laboratory_Medicine",
    "econ": "Economics",
    "elec": "Electronics",
    "ep": "Energy_and_Power",
    "fin": "Finance",
    "geo": "Geography",
    "his": "History",
    "liter": "Literature",
    "manage": "Manage",
    "mark": "Marketing",
    "mate": "Materials",
    "math": "Math",
    "mech": "Mechanical_Engineering",
    "music": "Music",
    "phar": "Pharmacy",
    "phys": "Physics",
    "psy": "Psychology",
    "pub_health": "Public_Health",
    "socio": "Sociology",
}

ALL_SUBJECTS = [cat for cats in DOMAIN_CAT2SUB_CAT.values() for cat in cats]
IMAGE_KEYS = [f"image_{i}" for i in range(1, 8)]


def parse_subjects(subjects: str) -> List[str]:
    if not subjects or subjects.upper() == "ALL":
        return list(ALL_SUBJECTS)
    parsed = []
    for item in subjects.split(","):
        key = item.strip()
        if not key:
            continue
        parsed.append(CAT_SHORT2LONG.get(key, key))
    unknown = [subject for subject in parsed if subject not in ALL_SUBJECTS]
    if unknown:
        raise ValueError(f"Unknown MMMU subject(s): {', '.join(unknown)}")
    return parsed


def parse_options(options) -> List[str]:
    if options is None:
        return []
    if isinstance(options, str):
        return list(ast.literal_eval(options))
    return list(options)


def get_multi_choice_info(options: Sequence[str]) -> Tuple[Dict[str, str], List[str]]:
    all_choices = []
    index2ans = {}
    for idx, option in enumerate(options):
        choice = chr(ord("A") + idx)
        all_choices.append(choice)
        index2ans[choice] = option
    return index2ans, all_choices


def replace_image_refs(text: str) -> str:
    return re.sub(r"<image\s*(\d+)>", r"Image \1", text)


def _collect_images(sample: Dict) -> List[Image.Image]:
    images = []
    for key in IMAGE_KEYS:
        image = sample.get(key)
        if image is None:
            continue
        if not isinstance(image, Image.Image):
            continue
        images.append(image.convert("RGB"))
    return images


def _compose_image_grid(images: Sequence[Image.Image], max_panel_size: int = 512, padding: int = 24) -> Image.Image:
    thumbs = []
    for image in images:
        thumb = image.copy()
        thumb.thumbnail((max_panel_size, max_panel_size), Image.Resampling.LANCZOS)
        thumbs.append(thumb)

    cols = math.ceil(math.sqrt(len(thumbs)))
    rows = math.ceil(len(thumbs) / cols)
    label_h = 28
    cell_w = max(image.width for image in thumbs) + padding * 2
    cell_h = max(image.height for image in thumbs) + padding * 2 + label_h
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(canvas)

    for idx, image in enumerate(thumbs):
        row, col = divmod(idx, cols)
        x0 = col * cell_w
        y0 = row * cell_h
        draw.text((x0 + padding, y0 + padding // 2), f"Image {idx + 1}", fill="black")
        x = x0 + (cell_w - image.width) // 2
        y = y0 + label_h + (cell_h - label_h - image.height) // 2
        canvas.paste(ImageOps.expand(image, border=1, fill="black"), (x - 1, y - 1))
    return canvas


def get_sample_image(sample: Dict, multi_image_mode: str = "grid") -> Optional[Image.Image]:
    images = _collect_images(sample)
    if not images:
        return None
    if len(images) == 1:
        return images[0]
    if multi_image_mode == "grid":
        return _compose_image_grid(images)
    if multi_image_mode == "first":
        return images[0]
    if multi_image_mode == "skip":
        return None
    raise ValueError(f"Unknown multi_image_mode: {multi_image_mode}")


def build_prompt(sample: Dict, multi_image_count: int = 1) -> Dict:
    options = parse_options(sample.get("options"))
    question = replace_image_refs(sample["question"])
    if multi_image_count > 1:
        question = (
            "The image input is a labeled grid. Use the panel labels "
            "(Image 1, Image 2, etc.) to match the question references.\n"
            + question
        )

    res = {
        "id": sample["id"],
        "question": question,
        "question_type": sample["question_type"],
        "answer": sample.get("answer"),
        "options": options,
    }
    if sample["question_type"] == "multiple-choice":
        index2ans, all_choices = get_multi_choice_info(options)
        option_text = "\n".join(f"({choice}) {index2ans[choice]}" for choice in all_choices)
        res["index2ans"] = index2ans
        res["all_choices"] = all_choices
        res["final_input_prompt"] = (
            f"{question}\n{option_text}\n"
            "Respond with only the option letter from the given choices. "
            "Do not include any other text."
        )
    else:
        res["index2ans"] = {}
        res["all_choices"] = []
        res["final_input_prompt"] = (
            f"{question}\n"
            "Respond with only the final short answer. Do not include explanations, reasoning, "
            "or an 'Answer:' prefix. Include units only if they are required."
        )
    return res


def process_sample(sample: Dict, multi_image_mode: str = "grid") -> Dict:
    images = _collect_images(sample)
    processed = build_prompt(sample, multi_image_count=len(images))
    processed["image"] = get_sample_image(sample, multi_image_mode=multi_image_mode)
    processed["num_images"] = len(images)
    return processed


def load_mmmu_dataset(data_path: str, split: str, subjects: Iterable[str], cache_dir: Optional[str] = None):
    try:
        from datasets import concatenate_datasets, load_dataset
    except ImportError as exc:
        raise ImportError("MMMU evaluation requires `datasets`; install it with `pip install datasets`.") from exc

    subsets = []
    for subject in subjects:
        subsets.append(load_dataset(data_path, subject, split=split, cache_dir=cache_dir))
    if not subsets:
        raise ValueError("No MMMU subjects selected.")
    return concatenate_datasets(subsets)


def build_answer_dict_from_dataset(dataset) -> Dict:
    answer_dict = {}
    for sample in dataset:
        options = parse_options(sample.get("options"))
        index2ans, all_choices = get_multi_choice_info(options)
        answer_dict[sample["id"]] = {
            "question_type": sample["question_type"],
            "ground_truth": sample.get("answer"),
            "all_choices": all_choices,
            "index2ans": index2ans,
            "category": "_".join(sample["id"].split("_")[1:-1]),
        }
    return answer_dict


def save_json(path: str, data) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_multi_choice_response(response: str, all_choices: Sequence[str], index2ans: Dict[str, str]) -> str:
    if not all_choices:
        return ""
    if response is None:
        return all_choices[0]
    response = str(response)
    choices_pattern = "".join(re.escape(choice) for choice in all_choices)
    explicit_patterns = [
        rf"(?:answer|final answer|the answer is)\s*[:：]?\s*[\(\[]?([{choices_pattern}])[\)\]]?",
        rf"^\s*[\(\[]?([{choices_pattern}])[\)\]]?\s*$",
    ]
    for pattern in explicit_patterns:
        matches = re.findall(pattern, response, flags=re.IGNORECASE)
        if matches:
            pred = matches[-1].upper()
            if pred in all_choices:
                return pred
    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    padded_response = f" {response} "
    candidates = []
    index_ans = True
    ans_with_brack = False

    for choice in all_choices:
        if f"({choice})" in padded_response:
            candidates.append(choice)
            ans_with_brack = True
    if not candidates:
        for choice in all_choices:
            if f" {choice} " in padded_response:
                candidates.append(choice)
    if not candidates and len(padded_response.split()) > 5:
        for choice, answer in index2ans.items():
            if answer and answer.lower() in padded_response.lower():
                candidates.append(choice)
                index_ans = False

    if not candidates:
        return all_choices[0]
    if len(candidates) == 1:
        return candidates[0]

    start_indexes = []
    for choice in candidates:
        if index_ans:
            pattern = f"({choice})" if ans_with_brack else f" {choice} "
            start_indexes.append(padded_response.rfind(pattern))
        else:
            start_indexes.append(padded_response.lower().rfind(index2ans[choice].lower()))
    return candidates[max(range(len(start_indexes)), key=start_indexes.__getitem__)]


def check_is_number(string: str) -> bool:
    try:
        float(string.replace(",", ""))
        return True
    except ValueError:
        return False


def normalize_str(string: str):
    string = str(string).strip()
    if check_is_number(string):
        return [round(float(string.replace(",", "")), 2)]
    string = string.lower()
    if len(string) == 1:
        return [" " + string, string + " "]
    return [string]


def extract_numbers(string: str) -> List[str]:
    pattern_commas = r"-?\b\d{1,3}(?:,\d{3})+\b"
    pattern_scientific = r"-?\d+(?:\.\d+)?[eE][+-]?\d+"
    pattern_simple = r"-?(?:\d+\.\d+|\.\d+|\d+\b)(?![eE][+-]?\d+)(?![,\d])"
    return (
        re.findall(pattern_commas, string)
        + re.findall(pattern_scientific, string)
        + re.findall(pattern_simple, string)
    )


def parse_open_response(response: str):
    response = str(response).strip().strip(".").lower()
    sub_responses = re.split(r"\.\s(?=[A-Z])|\n", response)
    indicators = ["could be ", "so ", "is ", "thus ", "therefore ", "final ", "answer ", "result "]
    key_responses = []

    for idx, resp in enumerate(sub_responses):
        cur_indicators = indicators + (["="] if idx == len(sub_responses) - 1 else [])
        shortest = None
        for indicator in cur_indicators:
            if indicator in resp:
                candidate = resp.split(indicator)[-1].strip()
                if shortest is None or len(candidate) < len(shortest):
                    shortest = candidate
        if shortest and shortest not in [":", ",", ".", "!", "?", ";", "'"]:
            key_responses.append(shortest)

    if not key_responses:
        key_responses = [response]

    pred_list = key_responses.copy()
    for resp in key_responses:
        pred_list.extend(extract_numbers(resp))

    normalized = []
    for pred in pred_list:
        normalized.extend(normalize_str(pred))
    return list(set(normalized))


def eval_multi_choice(gold, pred) -> bool:
    if isinstance(gold, list):
        return pred in gold
    return gold == pred


def eval_open(gold, pred) -> bool:
    norm_answers = []
    if isinstance(gold, list):
        for answer in gold:
            norm_answers.extend(normalize_str(answer))
    else:
        norm_answers = normalize_str(gold)

    for prediction in pred:
        if isinstance(prediction, str):
            for answer in norm_answers:
                if isinstance(answer, str) and answer in prediction:
                    return True
        elif prediction in norm_answers:
            return True
    return False


def evaluate_predictions(predictions: Dict, answer_dict: Dict, parse_mc_if_needed: bool = True) -> Dict:
    category_results = {}
    judge_dict = {}

    for data_id, pred in predictions.items():
        if data_id not in answer_dict:
            continue
        answer = answer_dict[data_id]
        category = answer.get("category") or "_".join(data_id.split("_")[1:-1])
        category_results.setdefault(category, {"num_example": 0, "correct": 0})
        q_type = answer["question_type"]
        if q_type == "multiple-choice":
            parsed_pred = str(pred).strip()
            all_choices = answer.get("all_choices") or []
            if parse_mc_if_needed and all_choices and (parsed_pred not in all_choices):
                parsed_pred = parse_multi_choice_response(parsed_pred, all_choices, answer.get("index2ans") or {})
            correct = eval_multi_choice(answer["ground_truth"], parsed_pred)
        else:
            correct = eval_open(answer["ground_truth"], parse_open_response(pred))

        category_results[category]["num_example"] += 1
        category_results[category]["correct"] += int(correct)
        judge_dict[data_id] = "Correct" if correct else "Wrong"

    detailed = {}
    for category, result in category_results.items():
        num = result["num_example"]
        detailed[category] = {
            "num_example": num,
            "acc": result["correct"] / num if num else 0.0,
        }

    printable = {}
    for domain, cats in DOMAIN_CAT2SUB_CAT.items():
        num = sum(detailed[cat]["num_example"] for cat in cats if cat in detailed)
        correct = sum(detailed[cat]["acc"] * detailed[cat]["num_example"] for cat in cats if cat in detailed)
        if num:
            printable[f"Overall-{domain}"] = {"num": int(num), "acc": round(correct / num, 3)}
        for cat in cats:
            if cat in detailed:
                printable[cat] = {
                    "num": int(detailed[cat]["num_example"]),
                    "acc": round(detailed[cat]["acc"], 3),
                }
    total_num = sum(result["num_example"] for result in detailed.values())
    total_correct = sum(result["acc"] * result["num_example"] for result in detailed.values())
    printable["Overall"] = {"num": int(total_num), "acc": round(total_correct / total_num, 3) if total_num else 0.0}
    return {"summary": printable, "subjects": detailed, "judge": judge_dict}
