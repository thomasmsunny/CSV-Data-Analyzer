# CSV Data Analyzer (Flask + Pandas)

A web-based data analysis tool with a custom HTML/CSS/JavaScript interface, backed by a **Python, Flask, Pandas and SQLite** server. Upload a CSV file and explore, clean and query it in the browser. Data stays on your own computer.

## Features
- Drag and drop CSV upload (auto-detects the delimiter and file encoding)
- Overview: rows, columns, missing cells, duplicate rows, data preview and summary statistics
- **Missing value detection**: count and percentage per column, with the affected rows highlighted
- **Data cleaning**: drop rows or fill nulls (mean, median, most frequent, custom value), remove duplicates, reset to the original file
- **Filtering and search**: global search, multiple column filters (contains, equals, comparisons, is missing), column sorting, pagination
- **Ask in English**: type a question such as "who has the lowest salary?" and the app converts it into SQL, shows the query and returns the result
- **SQL queries**: run read-only `SELECT` queries on your data (table name: `data`)
- Charts: value counts and histograms
- Download the filtered or cleaned data as CSV

## Run locally
```bash
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000 and upload `sample_data.csv` (included) or any CSV file.

## Ask in English: two modes
**Basic mode (default, no setup).** A built-in rule-based parser handles common questions:
- `who has the lowest salary`, `highest salary in IT`, `show the top 3 salary`
- `average salary by department`, `total salary per city`
- `how many people in Kochi`, `how many employees per department`
- `age more than 30`, `salary between 50000 and 70000`
- `show rows where city is missing`, `list unique department`

**AI mode (optional).** For free-form questions, set an Anthropic API key before starting the app. Only your question and the column names and types are sent, never your data rows. The generated SQL is validated and run read-only.
```bash
# Windows (Command Prompt)
set ANTHROPIC_API_KEY=your-key-here
# Windows (PowerShell)
$env:ANTHROPIC_API_KEY="your-key-here"
# Mac / Linux
export ANTHROPIC_API_KEY=your-key-here

python app.py
```
API usage is billed separately from a Claude chat subscription. If the AI call fails, the app falls back to basic mode.

## Project structure
- `app.py`: Flask REST API using Pandas for all data processing
- `nl2sql.py`: converts plain-English questions into SQL (rule-based parser plus optional Claude API)
- `static/index.html`: single-page interface (HTML, CSS, vanilla JavaScript)
- `sample_data.csv`: example dataset with missing values

## Tech stack
Python, Flask, Pandas, NumPy, SQLite, HTML, CSS, JavaScript

## Screenshots

![File Uploading](images/file_iploading.png)
![Overview](images/overview.png)
![Ask in English](images/query_prompt.png)
