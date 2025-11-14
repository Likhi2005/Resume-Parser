from datasets import Dataset
import json, os

def load_conll_file(path):
    # expects blank-line separated sentences, token label per line
    docs=[]
    tokens=[]
    labels=[]
    with open(path,"r",encoding='utf8') as f:
        for line in f:
            line=line.strip()
            if not line:
                if tokens:
                    docs.append({"tokens": tokens,"ner_tags": labels})
                    tokens=[]
                    labels=[]
                continue
            parts=line.split()
            tokens.append(parts[0])
            labels.append(parts[-1])
        if tokens:
            docs.append({"tokens": tokens,"ner_tags": labels})
    return docs

# collect files and build dataset
data=[]
for fname in os.listdir("data/conll"):
    if fname.endswith(".txt"):
        data.extend(load_conll_file(os.path.join("data/conll",fname)))
        
ds = Dataset.from_list(data)
ds.save_to_disk("data/hf_dataset")