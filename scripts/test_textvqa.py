from datasets import load_dataset

dataset = load_dataset(
    "lmms-lab/textvqa",
    split="validation"
)

print(dataset)

sample = dataset[0]

print("\nCOLUMNS:")
print(dataset.column_names)

print("\nFIRST SAMPLE:")
print(sample)

print("\nQUESTION:")
print(sample["question"])

print("\nANSWERS:")
print(sample["answers"])

print("\nIMAGE:")
print(sample["image"])

sample["image"].show()