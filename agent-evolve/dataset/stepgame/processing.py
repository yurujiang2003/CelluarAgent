from datasets import load_dataset

ds = load_dataset("ZhengyanShi/StepGame")  # 可能是 DatasetDict

for split in ds.keys():
    ds[split].to_json(f"stepgame_{split}.jsonl", orient="records", lines=True)

print("done")