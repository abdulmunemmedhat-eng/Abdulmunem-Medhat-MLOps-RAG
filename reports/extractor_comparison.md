# Extractor comparison

| extractor | arabic_chars | arabic_words | avg_arabic_word_len | single_letter_word_ratio | presentation_form_chars | arabic_probe_hits | latin_probe_hits |
|---|---|---|---|---|---|---|---|
| pdftotext | 3049 | 1182 | 2.58 | 0.339 | 0 | 7/25 | 10/10 |
| pymupdf | 3033 | 1142 | 2.66 | 0.354 | 0 | 6/25 | 10/10 |
| pdfplumber | 2605 | 687 | 1.49 | 0.678 | 1578 | 0/25 | 10/10 |
