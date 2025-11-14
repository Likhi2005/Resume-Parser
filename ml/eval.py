from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import sys, json
model_dir = sys.argv[1]  # models/ner-model
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForTokenClassification.from_pretrained(model_dir)
nlp = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

text = open(sys.argv[2]).read()  # sample resume text
res = nlp(text)
print(json.dumps(res, indent=2))
