# Sephora Skincare Satisfaction & Perceived Value

Tia Kashyap (`tiak2`) · Solo final project

Does a higher price tag actually buy higher customer satisfaction in skincare—and what do ingredient lists and review text tell us about what makes a product succeed?

This repo runs an end-to-end PySpark and Python pipeline across ~1,380 Sephora cleansers, moisturizers, and treatments (~720k reviews). Generated tables and plots live in [`results/`](results/).

## Setup & Reproduction

**Requirements:** Python 3.11, Java 17, and ~3 GB of free disk space. Tested on an 8 GB macOS machine running Spark with 4 local worker threads.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./download.sh
./run.sh
```
