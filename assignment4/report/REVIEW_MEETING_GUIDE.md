# Guide: review-møte for Del 5 (ca. 45 min)

Del 5 gir 30 poeng og må være en **ekte** gjennomgang i gruppa. Utkastet `report/review_record.tex` har
kandidatpunkter. Dere skal bruke dem som utgangspunkt, ikke kopiere dem. Det som står i `[TEAM]`-feltene, må være det
dere faktisk sa.

## Før møtet (10 min hver)
- Les `report/evidence_brief.pdf`: oppsummering, Del 2–4 og anbefalingstabellen i Del 6.
- Les `predictions/annotations.pdf`, der det står hvilke prediksjoner som slo til.
- Hver person noterer **én påstand de tviler på** før møtet.

## Roller
- **Ordstyrer:** holder tiden og skriver i `review_record.tex`.
- **Skeptiker:** skal argumentere *mot* anbefalingene. Bytt gjerne rolle halvveis.
- **Faktasjekker:** åpner `results/*.json` og sjekker tallene som diskuteres.

## Agenda

| Tid | Punkt | Hva dere skal ende opp med |
|---|---|---|
| 0–5 | Hvem, hvor, hvilke filer dere åpnet | Fyll inn «Meeting»-feltet |
| 5–15 | **1. Sterkeste evidens** | Velg én (1a eller 1b, eller deres egen). Skriv *hvorfor* den er sterkest, med ett tall. |
| 15–25 | **2. Påstand som går utover evidensen** | Velg én. Bli enige om hvordan teksten skal svekkes. **Gjør endringen i brief-en** og noter «før → etter». Brief-en har bare ca. 85 ord ledig: endringen må ikke øke ordtallet, eller dere må kutte like mange ord andre steder. |
| 25–35 | **3. Alternativ forklaring** | Velg én (3a, 3b eller deres egen), og skriv hvorfor. Skriv hvem som mener hva. En reell uenighet er verdifull: skriv den ned. |
| 35–42 | **4. Sammenligning med prediksjonene** | Koble hvert valgt punkt i 1–3 til en frosset prediksjons-ID (f.eks. 2b ↔ P3/M1b) og si om reviewen endrer vurderingen. Hva ville dere predikert annerledes neste gang? |
| 42–45 | Handlinger | Fyll inn «Actions taken after the review» med konkrete endringer og seksjonsnummer. |

## Skriveregler
- **Maks 1 000 ord.** Utkastet er ca. 700 ord, så slett kandidatene dere *ikke* velger.
- Skriv konkret: «X mente …, Y var uenig fordi …». Ikke skriv «gruppa diskuterte».
- Hvert punkt skal ha **ett tall eller én kilde** (tabell/fil).
- Fjern den røde «Draft»-boksen og alle `[TEAM]`-merkelapper til slutt.

## Etter møtet
1. Kompiler PDF-ene på nytt: `cd report && pdflatex review_record.tex` (to ganger). Hvis dere endret brief-en, kjør
   også `python3 wordcount.py evidence_brief` og `pdflatex evidence_brief.tex`, og sjekk at brief-en fortsatt er
   under 2 000 ord.
2. Fyll inn de to `[TEAM]`-feltene i `AI_assistance.md`.
3. Kopier PDF-ene til `submission/final/`. Gi review-filen et nytt navn uten «DRAFT».
4. **Ikke rør** `predictions/prediction_sheet.pdf` (den er frosset med hash).
