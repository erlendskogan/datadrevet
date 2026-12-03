# Assignment 4

> ## ➜ DETTE SKAL LEVERES (siste utkast 02.12.2026, frist 04.12.2026)
>
> **Alt i `submission/final/` leveres som separate filer:**
>
> | Fil | Hva |
> |---|---|
> | `IT3212_A4_Group50_evidence_brief.pdf` | Brief-en (Del 2–4 og 6), 1983 av 2000 ord |
> | `IT3212_A4_Group50_review_record.pdf` | Del 5, 985 av 1000 ord |
> | `IT3212_A4_Group50_prediction_sheet.pdf` | Del 1 slik den ble levert 13.11 (den frosne originalen ligger i zip-en: `predictions/prediction_sheet_ORIGINAL.pdf`) |
> | `IT3212_A4_Group50_prediction_annotations.pdf` | Annotasjonene til prediksjonsarket |
> | `IT3212_A4_Group50_AI_assistance.md` | AI-loggen (obligatorisk) |
> | `IT3212_A4_Group50_code_and_records.zip` | Hele `work/` (som `code_and_records/`): kode, `run_all.sh`, kjøringer, resultater, planer |
>
> **Til gruppa:** Les særlig gjennom brief-en og review-recorden i `submission/final/`, og si fra om noe er feil.
> Rediger aldri PDF-ene direkte. Kildene ligger i `report/*.tex` (brief, review record og annotasjoner; utenfor `work/`, ikke levert), og
> PDF-ene og zip-en må bygges på nytt etter endringer.
>
> **Ikke en del av leveransen:** `submission/part1/` (levert 13.11), `submission/REVIEW_MEETING_GUIDE.md`
> (agenda fra før møtet), `CLAUDE.md`, `report/` (LaTeX-kilder), `Assignment4Møte.pdf` og `Assignment 4.pdf`.

- **Frist (Canvas):** utvidet til 04.12.2026 (opprinnelig 30.11.2026)
- **Vekt:** 30 % av sluttkarakter – må bestås individuelt, ellers 0
- **Gjeninnlevering (A1–A3):** innen 30.11. Forbedring → snitt av gammel og ny; dårligere → gammel karakter beholdes.

Reinforcement learning: Q-learning vs PPO, med anbefalinger for tre driftssituasjoner. Gruppa valgte MsPacMan,
implementert som rutenettabstraksjonen «MiniMsPacMan» (se `work/README.md`).

## Oppgavetekst

`Assignment 4.pdf` (Del 1–6, 30+20+20+20+30+30 poeng).

## Status

- Del 1 er levert 13.11 og frosset før trening (SHA-256 i `work/predictions/FROZEN.txt`).
- Del 2–4 og 6: `report/evidence_brief.tex`. Summary og Del 6 er skrevet om av gruppa 02.12.2026.
- Del 5: `report/review_record.tex`, bygget på møtereferatet `Assignment4Møte.pdf` (30.11.2026).
- AI-bistanden står i `submission/final/IT3212_A4_Group50_AI_assistance.md`.

## Mappestruktur

- `work/` – kode, kjøringer, resultater og forhåndsregistrerte planer (blir `code_and_records/` i zip-en)
- `report/` – LaTeX-kildene til brief og review record (ikke levert)
- `submission/final/` – PDF-ene og AI-loggen som leveres
- `submission/final/IT3212_A4_Group50_code_and_records.zip` – `work/` zippet, leveres sammen med rapportene
- `brief/` – oppgavetekst og utdelt materiale
