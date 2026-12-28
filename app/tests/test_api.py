name: RAG API CI & DevSecOps Gate

on:
  push:
    branches: [ "main", "master" ]
  pull_request:
    branches: [ "main", "master" ]

jobs:
  test-and-scan:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python 3.11
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies and security tools
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt ruff bandit

      - name: Run Ruff (Critical Syntax & Logic Check)
        run: ruff check . --select E9,F63,F7,F82

      - name: Run Bandit (SAST Security Scan)
        run: bandit -r app/ -ll

      - name: Run Automated API Tests (Pytest)
        run: pytest -v
