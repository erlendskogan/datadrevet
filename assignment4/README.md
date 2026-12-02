# Assignment 4

> ## ➜ DETTE SKAL LEVERES (siste utkast 02.12.2026, frist 04.12.2026)
>
> **Én zip-fil:** `submission/IT3212_A4_Group50_complete.zip` (44 MB). Den inneholder alt:
>
> | Fil i zip-en | Hva |
> |---|---|
> | `IT3212_A4_Group50_evidence_brief.pdf` | Brief-en (Del 2–4 og 6), 1983 av 2000 ord |
> | `IT3212_A4_Group50_review_record.pdf` | Del 5, 993 av 1000 ord |
> | `IT3212_A4_Group50_prediction_sheet.pdf` | Del 1 slik den ble levert 13.11 (originalen: `..._ORIGINAL.pdf`) |
> | `IT3212_A4_Group50_prediction_annotations.pdf` | Annotasjonene til prediksjonsarket |
> | `IT3212_A4_Group50_AI_assistance.md` | AI-loggen (obligatorisk) |
> | `code_and_records/` | Hele `work/`: kode, `run_all.sh`, kjøringer, resultater, planer, LaTeX-kilder |
> | `README.md` | Kort oversikt for sensor |
>
> De samme PDF-ene og AI-loggen ligger også løst i `submission/final/`, til gjennomlesing eller hvis Canvas vil ha
> filene hver for seg.
>
> **Til gruppa:** Les særlig gjennom brief-en og review-recorden i `submission/final/`, og si fra om noe er feil.
> Rediger aldri PDF-ene direkte. Kildene ligger i `work/report/*.tex` og `work/predictions/annotations.tex`, og
> PDF-ene og zip-en må bygges på nytt etter endringer.
>
> **Ikke en del av leveransen:** `submission/part1/` (levert 13.11), `submission/REVIEW_MEETING_GUIDE.md`
> (agenda fra før møtet), `CLAUDE.md`, `Assignment4Møte.pdf` (en kopi ligger i zip-en) og `Assignment 4.pdf`.

- **Frist (Canvas):** utvidet til 04.12.2026 (opprinnelig 30.11.2026)
- **Vekt:** 30 % av sluttkarakter – må bestås individuelt, ellers 0
- **Gjeninnlevering (A1–A3):** innen 30.11. Forbedring → snitt av gammel og ny; dårligere → gammel karakter beholdes.

Reinforcement learning: Q-learning vs PPO, med anbefalinger for tre driftssituasjoner. Gruppa valgte MsPacMan,
implementert som rutenettabstraksjonen «MiniMsPacMan» (se `work/README.md`).

## Oppgavetekst

`Assignment 4.pdf` (Del 1–6, 30+20+20+20+30+30 poeng).

## Status

- Del 1 er levert 13.11 og frosset før trening (SHA-256 i `work/predictions/FROZEN.txt`).
- Del 2–4 og 6: `work/report/evidence_brief.tex`. Summary og Del 6 er skrevet om av gruppa 02.12.2026.
- Del 5: `work/report/review_record.tex`, bygget på møtereferatet `Assignment4Møte.pdf` (30.11.2026).
- AI-bistanden står i `work/AI_assistance.md`.

## Mappestruktur

- `work/` – kode, kjøringer, resultater, forhåndsregistrerte planer og LaTeX-kilder (blir `code_and_records/` i zip-en)
- `submission/final/` – PDF-ene og AI-loggen som leveres
- `submission/IT3212_A4_Group50_complete.zip` – hele leveransen i én fil
- `brief/` – oppgavetekst og utdelt materiale
