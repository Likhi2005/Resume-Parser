import pdfplumber
from pathlib import Path

def extract_text_from_pdf(pdf_path: str) -> str:
    text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text.append(t)
    return "\n".join(text)


if __name__ =="__main__":
    import sys
    p = sys.argv[1]
    print(extract_text_from_pdf(p))