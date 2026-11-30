# CLAUDE.md

Les `ARCHITECTURE.md` før du foreslår design eller skriver kode.
Sjekk `FINDINGS.md` (gitignored, lokal) for funn fra tidligere økter.

## Ikke-forhandlingsbare regler

- **Ikke endre chap-core.** Kun lesing og import.
- **Gjenbruk chap-core.** Metrikker, terskler og scoring reimplementeres ikke.
- **Koden regner, LLM-en formulerer.** Alle tall og klassifiseringer gjøres i kode (facts-laget) før LLM-kallet.
- **Ingen leverandørbinding.** LLM-klienten er leverandøruavhengig og støtter alle lokale LLM-backends (Ollama, vLLM, llama.cpp, OpenAI-kompatible endepunkt) — ikke lås til én.
- **Privacy.** LLM-en kjører lokalt, under driftsansvarliges kontroll (teamvedtak 2026-11-26). chap_llm kaller ikke eksterne LLM-API-er og anonymiserer ikke stedsnavn. Facts-laget sender kun avledede, aggregerte metrikker — aldri rå caseantall eller pasientdata. Klienten dokumenterer dette i config og logger en advarsel når host ikke er lokal. Eksternt API (f.eks. Claude) kun i utvikling, kun med eksempeldata. Se "Privacy" i `ARCHITECTURE.md`.
- **Test før du går videre.** Ny kode → pytest-tester → grønt → neste steg.
- **Visualisering.** `chap_llm` returnerer JSON. Frontend renderer. Ingen PNG/HTML her.

## Konvensjoner

- Python ≥ 3.13, Pydantic v2, pytest, uv
- `Optional` for felt som kan mangle — aldri `0` eller tom streng som fravær
- Pipeline-rekkefølge: `adapter → contract → facts → prompt → LLM → check → eval`

## Jira og PR

- Se `.claude/commands/jira.md` for prosjekt, komponenter og labels.
- PR reviewer: Knut Rand. Følg chap-core sin PR-mal (Summary / Review needed / Test plan).
