from datasets import load_dataset

def main():
    data = load_dataset("galileo-ai/ragbench", "techqa")
    for split, ds in data.items():
        df = ds.to_pandas()[["question", "documents", "response", "adherence_score"]].dropna()
        df["evidence"] = df.documents.map(" ".join)
        df["answer"], df["label"] = df.response, df.adherence_score.astype(int)
        df[["question", "evidence", "answer", "label"]].to_csv(f"data/processed/{split}.csv", index=False)
        print(split, len(df), df.label.value_counts().to_dict())

if __name__ == "__main__":
    main()
