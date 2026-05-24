import os
import json
import argparse
import pandas as pd


def _save_submission_table(df, upload_dir, experiment):
    xlsx_path = os.path.join(upload_dir, f"{experiment}.xlsx")
    csv_path = os.path.join(upload_dir, f"{experiment}.csv")

    # Prefer xlsx when the writer dependency exists; otherwise fall back to csv
    # so large benchmark sweeps do not fail at the very end.
    for engine in ("openpyxl", "xlsxwriter"):
        try:
            df.to_excel(xlsx_path, index=False, engine=engine)
            print(f"[convert_mmbench] wrote {xlsx_path} with engine={engine}")
            return
        except ModuleNotFoundError as e:
            print(f"[convert_mmbench] missing optional dependency for engine={engine}: {e}")
        except ImportError as e:
            print(f"[convert_mmbench] cannot use engine={engine}: {e}")

    df.to_csv(csv_path, index=False)
    print(f"[convert_mmbench] wrote fallback csv: {csv_path}")

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation-file", type=str, required=True)
    parser.add_argument("--result-dir", type=str, required=True)
    parser.add_argument("--upload-dir", type=str, required=True)
    parser.add_argument("--experiment", type=str, required=True)

    return parser.parse_args()

if __name__ == "__main__":
    args = get_args()

    df = pd.read_table(args.annotation_file)

    cur_df = df.copy()
    cur_df = cur_df.drop(columns=['hint', 'category', 'source', 'image', 'comment', 'l2-category'])
    cur_df.insert(6, 'prediction', None)
    for pred in open(os.path.join(args.result_dir, f"{args.experiment}.jsonl")):
        pred = json.loads(pred)
        cur_df.loc[df['index'] == pred['question_id'], 'prediction'] = pred['text']

    _save_submission_table(cur_df, args.upload_dir, args.experiment)
