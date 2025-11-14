from transformers import AutoTokenizer

def align_labels_with_tokenization(labels,tokens,tokenizer,label2id,label_all_tokens=True):
    tokenized_inputs = tokenizer(tokens,
                                 is_split_into_words=True,
                                 truncation=True,
                                 max_length=512)
    word_ids = tokenized_inputs.word_ids()
    previous_word_idx=None
    label_ids =[]
    for word_idx in word_ids:
        if word_idx is None:
            label_ids.append(-100)
        elif word_idx != previous_word_idx:
            # start of a new word
            label_ids.append(label2id[labels[word_idx]])
        else:
             # same word, inside wordpiece tokens
              if label_all_tokens:
                # for IOB: if label is B-xxx, convert to I-xxx for subtokens
                lab = labels[word_idx]
                if lab.startswith("B-"):
                    lab = "I-" + lab.split("-",1)[1]
                    label_ids.append(label2id.get(lab, label2id["O"]))
                else:
                    label_ids.append(-100)
        previous_word_idx = word_idx
    tokenized_inputs["labels"] = label_ids
    return tokenized_inputs