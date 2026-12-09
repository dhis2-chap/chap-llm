# CLAUDE.md

Les `ARCHITECTURE.md` før du foreslår design eller skriver kode.
Sjekk `FINDINGS.md` (gitignored, lokal) for funn fra tidligere økter.

## Ikke-forhandlingsbare regler

- **Ikke endre chap-core.** Kun lesing og import.
- **Gjenbruk chap-core.** Metrikker, terskler og scoring reimplementeres ikke.
- **Koden regner, LLM-en formulerer.** Alle tall og klassifiseringer gjøres i kode (facts-laget) før LLM-kallet.
- **Ingen leverandørbinding.** LLM-klienten er leverandøruavhengig og støtter alle lokale LLM-backends (Ollama, vLLM, llama.cpp, OpenAI-kompatible endepunkt) — ikke lås til én.
- **Privacy.** LLM-en kjører lokalt, under driftsansvarliges kontroll (teamvedtak 2026-11-25). I produksjon kaller chap_llm ikke eksterne LLM-API-er, og den anonymiserer ikke stedsnavn. Facts-laget sender kun avledede, aggregerte metrikker — aldri rå caseantall eller pasientdata. Klienten dokumenterer dette i config og logger en advarsel når host ikke er lokal. I utvikling kan klienten bruke lokal Ollama eller Claude via det OpenAI-kompatible endepunktet; Claude kun med eksempel- eller syntetiske data, aldri ekte landdata. Byttet er kun config. Se "Privacy" i `ARCHITECTURE.md`.
- **Test før du går videre.** Ny kode → pytest-tester → grønt → neste steg.
- **Visualisering.** `chap_llm` returnerer JSON. Frontend renderer. Ingen PNG/HTML her.

## Konvensjoner

- Python ≥ 3.13, Pydantic v2, pytest, uv
- `Optional` for felt som kan mangle — aldri `0` eller tom streng som fravær
- Pipeline-rekkefølge: `adapter → contract → facts → prompt → LLM → check → eval`

## Jira og PR

- Se `.claude/commands/jira.md` for prosjekt, komponenter og labels.
- PR-beskrivelser følger malen i `.github/PULL_REQUEST_TEMPLATE.md`: Summary / Review needed / Test plan. Fyll alltid ut `Review needed` (`quick-merge`, `check: <hva>` eller `full`), siden den styrer reviewdybden.
- PR-beskrivelser er så korte som mulig: Summary er ett kort avsnitt, Review needed én linje, og Test plan én linje per punkt. Ingen detaljlister over hver endring (de står i commitene) og ingen lange resultater (pek til FINDINGS.md eller en fil i stedet).
- Review-prosessen og sjekkpunkter for chap-llm står i `docs/contributor/pr_review.md`. `pr-review`-skillen (`.claude/skills/pr-review/SKILL.md`) følger den.
