# SIGNOVA — NLP Developer Quickstart

## 1. Run Backend Test Suite, Linter & Security Scan
```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -v
.\.venv\Scripts\python.exe -m ruff check backend
.\.venv\Scripts\python.exe -m bandit -r backend/app -q
```

## 2. Export / Inspect OpenAPI Schema Without Starting Network Server
```powershell
.\.venv\Scripts\python.exe -c "import json; from backend.app.main import create_app; print(json.dumps(list(create_app().openapi()['paths'].keys()), indent=2))"
```

## 3. Optional Environment Variables for External Provider
Never commit `.env` or API secrets:
```env
NLP_EXTERNAL_PROVIDER_ENABLED=false
NLP_PROVIDER=not_configured
NLP_MODEL=
NLP_BASE_URL=
NLP_API_KEY=
NLP_REQUEST_TIMEOUT=5.0
NLP_MAX_OUTPUT_TOKENS=256
```

## 4. Programmatic Quick Example (Normalization & Analysis)
```python
from backend.app.nlp.arabic_intelligence import ArabicEnglishLanguageAnalyzer
from backend.app.schemas.common import SpokenLanguage

analyzer = ArabicEnglishLanguageAnalyzer()
result = analyzer.analyze("د. طارق مش عايز يروح المستشفى بكرة؟", language_hint=SpokenLanguage.AR_EG)
print(result.negated, result.is_question, result.time_references)
```
