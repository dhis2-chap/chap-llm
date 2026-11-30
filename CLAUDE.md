# CLAUDE.md

Les `ARCHITECTURE.md` før du foreslår design eller skriver kode.
Sjekk `FINDINGS.md` (gitignored, lokal) for funn fra tidligere økter.

## Ikke-forhandlingsbare regler

- **Ikke endre chap-core.** Kun lesing og import.
- **Gjenbruk chap-core.** Metrikker, terskler og scoring reimplementeres ikke.
- **Koden regner, LLM-en formulerer.** Alle tall og klassifiseringer gjøres i kode (facts-laget) før LLM-kallet.
- **Ingen leverandørbinding.** LLM-klienten støtter lokal LLM og ekstern API — ikke lås til én.
- **Privacy.** Facts-laget er personverngrensen. Ingenting identifiserbart eller rått sendes til ekstern LLM — kun anonymiserte, aggregerte metrikker. Stedsnavn erstattes alltid. Se "Privacy" i `ARCHITECTURE.md`.
- **Test før du går videre.** Ny kode → pytest-tester → grønt → neste steg.
- **Visualisering.** `chap_llm` returnerer JSON. Frontend renderer. Ingen PNG/HTML her.

## Konvensjoner

- Python ≥ 3.13, Pydantic v2, pytest, uv
- `Optional` for felt som kan mangle — aldri `0` eller tom streng som fravær
- Pipeline-rekkefølge: `adapter → contract → facts → prompt → LLM → check → eval`

## Jira og PR

- Se `.claude/commands/jira.md` for prosjekt, komponenter og labels.
- PR-beskrivelser følger malen i `.github/PULL_REQUEST_TEMPLATE.md`: Summary / Review needed / Test plan. Fyll alltid ut `Review needed` (`quick-merge`, `check: <hva>` eller `full`), siden den styrer reviewdybden.
- Review-prosessen og sjekkpunkter for chap-llm står i `docs/contributor/pr_review.md`. `pr-review`-skillen (`.claude/skills/pr-review/SKILL.md`) følger den.
