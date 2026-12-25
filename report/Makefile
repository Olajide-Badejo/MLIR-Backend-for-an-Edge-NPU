# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# Build the report. Regenerates the macros and tables from the committed
# results, then compiles with tectonic, which runs the whole LaTeX and BibTeX
# loop in one invocation. Ported from v1's report/Makefile at b276195
# (ADR 0062).
PYTHON ?= python3

.PHONY: all check clean

all: main.pdf

main.pdf: main.tex references.bib $(wildcard sections/*.tex) scripts/results_to_tex.py
	$(PYTHON) scripts/results_to_tex.py
	tectonic main.tex

check:
	$(PYTHON) scripts/results_to_tex.py --check

clean:
	rm -f main.pdf main.aux main.bbl main.blg main.log main.out main.toc
