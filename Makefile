# The gate before any merge: tests, then the documentation numbers, then the
# extractive path measured on the 30-question set. Nothing here needs an API key,
# a GPU or torch.
#
#   make verify      # the gate
#   make vectors     # rebuild chunks + the committed vectors + meta.json
#   make stats       # rewrite the README numbers from the files
#   make eval        # the extractive 30-question table, no bar

PYTHON ?= python3
BAR ?= 22

.PHONY: verify test vectors stats eval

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
