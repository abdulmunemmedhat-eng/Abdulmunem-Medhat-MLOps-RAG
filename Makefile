# The gate before any merge: tests, then the documentation numbers, then the
# extractive path measured on the 30-question set. Nothing here needs an API key,
# a GPU or torch.
#
#   make verify      # the gate
#   make vectors     # rebuild chunks + the committed vectors + meta.json
#   make stats       # rewrite the README numbers from the files
#   make eval        # the extractive 30-question table, no bar

PYTHON ?= python3
BAR ?= 21

.PHONY: verify test vectors stats eval variants doc2query

verify:
	$(PYTHON) -m pytest -q
	$(PYTHON) scripts/readme_stats.py --check
	$(PYTHON) eval/run_static.py --out reports/eval30_static_after.csv --fail-under $(BAR) --quiet

test:
	$(PYTHON) -m pytest -q

vectors:
	$(PYTHON) tools_build_vectors.py
	$(PYTHON) scripts/readme_stats.py --write

stats:
	$(PYTHON) scripts/readme_stats.py --write

eval:
	$(PYTHON) eval/run_static.py --out reports/eval30_static_after.csv

# the experiment harness: every variant on both question sets, with the mean
# answer length next to the score (eval/run_variants.py has the definitions)
variants:
	$(PYTHON) eval/run_variants.py

# the generated questions: how many, and how well the channel finds the
# sentence a question came from (no API key, no model)
doc2query:
	$(PYTHON) scripts/build_doc2query.py --stats
	$(PYTHON) eval/doc2query_eval.py
