# Knowledge base cleaning report

Source: `data/raw/mlops-mena-knowledge-base-messy.pdf`  
Output: `data/clean_kb.jsonl` (252 records, 24784 characters)  
Citation page = physical PDF page (see the footer note below).

## Extractor comparison

A broken Arabic extraction shows up as many single-letter words and short average word length: the letters survive as isolated glyphs with no joining. Real Arabic prose averages ~5 characters per word.

| extractor | arabic_chars | arabic_words | avg_arabic_word_len | single_letter_word_ratio | presentation_form_chars | arabic_probe_hits | latin_probe_hits |
|---|---|---|---|---|---|---|---|
| pdftotext | 3049 | 1182 | 2.58 | 0.339 | 0 | 7/25 | 10/10 |
| pymupdf | 3033 | 1142 | 2.66 | 0.354 | 0 | 6/25 | 10/10 |
| pdfplumber | 2605 | 687 | 1.49 | 0.678 | 1578 | 0/25 | 10/10 |


The text layer alone yields 3,049 Arabic characters at 2.58 letters per word with 34% single-letter words: broken. The hybrid path used here (text layer for Latin, masked Tesseract `ara` for Arabic) gives 2563 Arabic characters at 4.73 letters per word with 3% single-letter words in the cleaned output, which is normal Arabic.

## Traps

| trap | measured on the output | count | how it was handled |
|---|---|---|---|
| Arabic text broken by the PDF | presentation forms (U+FB50-FEFF) left | 0 | kept the text layer, Tesseract ara only where the layer is empty |
| Arabic-Indic digits ٠-٩ | digits left | 0 | converted to Western digits |
| Arabic percent sign ٪ | ٪ left | 0 | converted to % |
| Reversed parentheses ')text(' | reversed pairs left | 1 | swapped back to '(text)' |
| Three date formats for one day | numeric or month-name dates left | 0 | unified to ISO yyyy-mm-dd, day first |
| Cookie banner and 'Accept all' | cookie lines left | 0 | dropped as furniture |
| Lorem ipsum filler | lorem lines left | 0 | dropped as furniture |
| Legal disclaimer paragraph | disclaimer lines left | 0 | dropped as furniture |
| Printed header/footer page numbers | 'Page N / M' lines left | 0 | dropped; physical PDF page is the citation page |
| Scrambled FAQ | Q/A pairs written | 10 | re-paired by overlap plus adjacency |
| Appendix A and C | appendix sections left | 0 | dropped as outdated |
| Old team version (3b, v1) | v1 team section left | 0 | dropped; the CURRENT team section is kept |
| Pasted-again sections (courses p10, refunds p17) | paste annotations left in titles | 0 | annotation stripped; duplicate rows dropped, unique rows kept |
| OCR letter confusions (Tearn, Ahrned, rnin) | such tokens left | 0 | repaired |
| Wrong year 2016-12-04 | 2016-12-04 left | 0 | corrected to 2026-12-04 |

## Actions taken

- `date_iso`: 30
- `digits_western`: 1
- `drop_editor_note`: 1
- `drop_furniture`: 2
- `drop_section`: 19
- `faq_pair`: 10
- `merge_block`: 28
- `ocr_fix`: 2
- `paren_swap`: 35

### FAQ pairs rebuilt

- Q: Can researchers get help?  ->  A: Yes, with reproducibility, tooling and engineering for publishable work; bring t  (score: forced)
- Q: How fast is payment verified?  ->  A: usually 1-2 business days. من يوم ليومين عمل.  (score: forced)
- Q: Where do I ask about booking or courses?  ->  A: contact the Academy (academy.mlopsmena.com/en/contact). Anything else: the commu  (score: forced)
- Q: Is MLOps MENA free?  ->  A: Yes. Sessions, roadmaps, articles, guides and community support are free. Paid c  (score: 4)
- Q: Do I need an ML background?  ->  A: Not for the community or the roadmaps. The Basic MLOps Engineer Roadmap starts f  (score: 2)
- Q: هل التسجيلات بتفضل متاحة؟  ->  A: أول سيشن بتفضل على يوتيوب دايما والباقي بيتشال بعد 48 ساعة.  (score: 4)
- Q: Which roadmap should I start with?  ->  A: New to the field → Basic MLOps Engineer. DevOps/SRE/platform → DevOps to MLOps T  (score: 2)
- Q: How long does the attendance form stay open?  ->  A: Until the course fully ends. Course material also stays available and is resent   (score: 4)
- Q: طبيعي أحسإني تايه وبسمع مصطلحات جديدة؟  ->  A: أيوه, ده طبيعي وعلامة إنك بتتقدم. اكتب كل مصطلح, ودور على crash course على يوتيو  (score: 4)
- Q: How do I get a certificate for the MLOps Practitioner course?  ->  A: Watch all required videos to the end (or mark complete) and score at least 80 %   (score: 6)

### Sections dropped

- p6 3b. Team (v1 - homepage block, older wording): old team version (v1) superseded by the CURRENT team section
- p6 3b. Team (v1 - homepage block, older wording): old team version (v1) superseded by the CURRENT team section
- p6 3b. Team (v1 - homepage block, older wording): old team version (v1) superseded by the CURRENT team section
- p6 3b. Team (v1 - homepage block, older wording): old team version (v1) superseded by the CURRENT team section
- p6 3b. Team (v1 - homepage block, older wording): old team version (v1) superseded by the CURRENT team section
- p6 3b. Team (v1 - homepage block, older wording): old team version (v1) superseded by the CURRENT team section
- p6 3b. Team (v1 - homepage block, older wording): old team version (v1) superseded by the CURRENT team section
- p19 Appendix A - About (older copy, kept "just in case"): Appendix A
- p19 Appendix A - About (older copy, kept "just in case"): Appendix A
- p19 Appendix A - About (older copy, kept "just in case"): Appendix A
- p19 Appendix A - About (older copy, kept "just in case"): Appendix A
- p19 Appendix C - Glossary (irrelevant to the community, left from a: Appendix C
- p19 Appendix C - Glossary (irrelevant to the community, left from a: Appendix C
- p19 Appendix C - Glossary (irrelevant to the community, left from a: Appendix C
- p19 Appendix C - Glossary (irrelevant to the community, left from a: Appendix C
- p19 Appendix C - Glossary (irrelevant to the community, left from a: Appendix C
- p19 Appendix C - Glossary (irrelevant to the community, left from a: Appendix C
- p19 Appendix C - Glossary (irrelevant to the community, left from a: Appendix C
- p19 Appendix C - Glossary (irrelevant to the community, left from a: Appendix C

## Page numbers

The printed footer on physical pages 16 and 17 is swapped (page 16 carries footer 17 and the reverse). Every `page_number` here is the physical PDF page, which is what a reader sees and what a citation should point at.

