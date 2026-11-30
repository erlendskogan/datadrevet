# CLAUDE.md – IT3212 Assignment 4 (gruppe 50): Q-learning vs PPO

Mappen inneholder hele assignment 4 i IT3212 Datadrevet programvare (NTNU, høst 2026). Gruppe 50 består av Eira,
Jesper, Erlend, Even og Synne. Del 1 (prediksjonsarket) hadde frist 13.11.2026. Resten har frist 30.11.2026, er ferdig og ligger i
`submission/final/`.

**Til Claude:** Brukeren er et gruppemedlem som vil forstå oppsettet. Svar på norsk. Forklar med tall og filstier
fra denne mappa, og si fra når noe er gjort i ettertid (post hoc) og ikke forhåndsregistrert. Les reglene i
seksjon 7 før du endrer noe.

## 1. Historien på ett minutt
- **Oppgaven** (`Assignment 4.pdf`, Del 1–6, 30+20+20+20+30+30 = 150 poeng) går ut på å sammenligne Q-learning og
  PPO og anbefale én av dem for tre situasjoner: klasseromsdemo, gjentatt drift under usikkerhet, og drift etter at
  miljøet er endret.
- **Miljøet.** Vi valgte MsPacMan, men laget en egen rutenett-abstraksjon, «MiniMsPacMan». Kartet er 7×11. Agenten
  starter i (3,1), og frukten (målet) ligger i (3,9).
  - **Kort rute:** langs rad 3, gjennom krysset (3,5). Der patruljerer et spøkelse opp og ned i kolonne 5 (rad 3–5).
  - **Lang rute:** via rad 1. Den er trygg, men 4 steg lengre.
  - **Hvorfor ikke Atari:** Atari-versjonen har ingen ren slip-kontroll og ikke noe kart som kan byttes ut. I
    tillegg trengs GPU, og vi har ingen.
- **Settings:**
  - A: deterministisk.
  - B: slip 0.2, det vil si at 20 % av handlingene blir byttet med en tilfeldig annen handling.
  - C: B pluss et steg-straff på −0.04.
  - D: B-agentene evalueres uten mer trening på to nye kart. D1 er speilvendt (`unseen_flip`), D2 er rotert
    (`unseen_rot`).
- **Hovedfunn**, med per-agent-gjennomsnitt over 10 seeds og 200 testepisoder per agent:
  - **B:** Q-learning og PPO har like høy suksess (0.87 mot 0.86), men feiler på ulik måte:
    - Q-learning tar den korte, risikable ruten i 7 av 10 seeds og blir tatt i 12 % av episodene.
    - PPO tar den lange ruten i 6 av 10 seeds og blir tatt i 7 %, men én seed går i løkke.
  - **C:** Steg-straffen gjør begge raskere, men de blir tatt oftere (feilraten øker med +0.10 for begge).
  - **D:** Ingen av agentene overfører pålitelig til nye kart.
    - Q-learning får 0.54 på D1, men det er et koordinat-sammentreff. På D2 får den 0.02.
    - PPO får 0.38 på D1 og 0.19 på D2.
  - **Bekreftelseskjøringen** (nye seeds 10–19 og nye episoder 40000–40199):

    | Agent | Suksess |
    |---|---|
    | Optimistisk Q-learning (Q0 = 1) | 0.998 |
    | PPO, entropi 0.1 | 0.98 |
    | Tunet PPO | 0.92 |
    | Tunet Q-learning | 0.81 |
  - **Kjøretid:** Q-learning er 9.5 ganger billigere per interaksjon (3.2 s mot 30.3 s per 100k interaksjoner).
- **Anbefalinger** (Del 6):

  | Situasjon | Anbefaling |
  |---|---|
  | Klasseromsdemo | Tabulær Q-learning |
  | Drift under usikkerhet | Q-learning med optimistisk Q0 = 1 (PPO med entropi 0.1 hvis budsjettet er under ca. 70k interaksjoner) |
  | Etter miljøendring | Ingen av dem er godt nok støttet |
- **Mekanismen** (Del 3 og Del 5):
  - Med Q0 = 0 blir verdiene på den ruten som utforskes minst, liggende for lavt («stale values», hypotese H2).
    Derfor lærer agenten ruten den har besøkt mest.
  - Med Q0 = 1 starter alle verdiene for høyt. Den grådige policyen prøver da den risikable korte ruten om igjen,
    helt til verdien har falt under den lange rutens. Det kaller vi eliminasjon.
  - Dekningen kommer altså av eliminasjon, ikke av mer ε-utforskning. Se `results/review_update_counts.json`.

## 2. Leserekkefølge
1. `submission/final/IT3212_A4_Group50_evidence_brief.pdf`. Kilden er `work/report/evidence_brief.tex`. Les
   Summary, deretter Del 6-tabellen og så Del 2–4.
2. `work/predictions/annotations.pdf`, som viser hvilke frosne prediksjoner som slo til (20 av 38 støttet).
3. `submission/final/IT3212_A4_Group50_review_record.pdf` (Del 5). Sammenlign den med møtereferatet
   `Assignment4Møte.pdf`.
4. `work/AI_assistance.md`, som viser hva AI-en gjorde og hva gruppa godtok.
5. Koden ved behov. Start med `work/code/mazeenv.py`, `agents.py` og `runlib.py`, deretter `work/run_all.sh`.

## 3. Del for del: hvor svaret står og hvor det er svakest
| Del | Hvor | Svakeste punkt (fra uavhengige AI-gjennomganger, estimat ca. 128/150 totalt) |
|---|---|---|
| 1 Prediksjoner (30) | `work/predictions/prediction_sheet.pdf` (frosset), `FROZEN.txt` | AI formaliserte gruppas utkast og foreslo tersklene; de første kjøringene er fra 11.11 kl. 09:49 (arket ble frosset 09:48), så hvis arket ble lastet opp på Canvas etter det, er det hashen i `FROZEN.txt` (tatt mens `runs/` var tom) som beviser at prediksjonene kom først |
| 2 Settings (20) | brief Del 2, tabell 2, figur 2–4, `results/part2_summary.json` | budsjettet er begrunnet ut fra beregningskostnad; tabellene er tette |
| 3 Mekanismer (20) | brief Del 3, tabell 3–4 og 7, `results/part3_summary.json`, `diagnostic.json` | diagnosen (Double Q 3/10 mot 2/10 seeds, p = 1.0) har for lite styrke; mange probes er post hoc |
| 4 Episoder (20) | brief Del 4, tabell 5 og 11, `results/part4_episodes.json` | E9 er bare så vidt «surprising» |
| 5 Review (30) | `work/report/review_record.tex` | valget i 5.2 og hele 5.4 ble delegert til AI (merket «AI»); resultatet fra 5.3 er ikke diskutert i gruppa |
| 6 Anbefalinger (30) | brief, tabell 6 | forklarbarhet er ikke testet med mennesker; vinneren for usikkerhet ble funnet post hoc (men er bekreftet på nye seeds) |

## 4. Kart over filene
- `Assignment 4.pdf`: oppgaveteksten. `Assignment4Møte.pdf`: det rå referatet fra review-møtet 30.11.
- `README.md`: kort status (norsk). `work/README.md`: reproduksjon, en tabell over alle skript, og seeds (engelsk).
- `work/code/`: skriptene er nummerert i kjørerekkefølge. `run_all.sh` kjører alt (ca. 35 min på CPU).
  - `mazeenv.py` (miljø), `agents.py` (Q-learning/Double Q, PPO), `runlib.py` (trening og evaluering),
    `common.py` (settings, budsjett, seed-lister), `dp.py` (value iteration, Q*), `analysis_lib.py` (lasting, CI).
  - `01` tuning, `02` hovedkjøringer, `03` Del 3, `09*` diagnose og probes, `10` bekreftelse, `12` statistikk,
    `13` sjekken fra Del 5, `04/06/07/08/11` tabeller, figurer og prediksjonsscoring.
- `work/runs/<gruppe>/`: én agent per fil.
  - `<algo>_<setting>_s<seed>[_tag].json.gz` inneholder config, versjoner, alle treningsepisoder, kurve og
    evaluering.
  - `_model.npz` inneholder Q-tabell og telling (Q-learning) eller vekter (PPO).
  - `_traces.json.gz` finnes bare i `runs/main`, med hvert evalueringssteg.
- `work/results/`: alle tall i rapportene kommer herfra (`*.json`). `*.log` er de rå kjøreloggene.
- `work/predictions/`: det frosne arket med hasher, annotasjoner og forhåndsregistrerte planer (`*_plan.md` +
  `.sha256`).
- `work/report/`: LaTeX-kilder, `tables/` (generert av `11_report_tables.py`) og `wordcount.py`.
- `work/figures/`: alle figurer. Hver figurtekst i brief-en har en `Source:`-linje.
- `submission/final/`: det som leveres. Det er byggede kopier, så rediger kildene i `work/`.

**Historiske eller forvirrende filer** (ikke en del av svaret):
- `submission/REVIEW_MEETING_GUIDE.md` og `work/report/REVIEW_MEETING_GUIDE.md`: agenda fra før møtet. Den nevner
  `[TEAM]`-felt som er fjernet.
- `work/report/review_record_premeeting_draft.tex`: AI-kandidatene fra før møtet. De beholdes som dokumentasjon.
- `work/report/review_conflicts.md`: logg over uenigheter mellom AI-reviewerne.
- `work/predictions/prediction_sheet_ORIGINAL.*`: arket før AI-avsnittet ble rettet 12.11. Det er hashet.

## 5. Dataformater (for å regne selv)
- Handlinger, i indeksrekkefølge: `NOOP, UP, RIGHT, DOWN, LEFT`. UP fra start betyr lang rute, RIGHT betyr kort.
- Tilstand: `state_id = (rad*11 + kol)*4 + fase` (4 spøkelsesfaser, 308 tilstander). `Q` og `N` i `_model.npz`
  har formen (308, 5). Bruk `N.reshape(7, 11, 4, 5)` for å få celler.
- PPO bruker 81 agent-sentrerte features og et MLP med 2×64.
- Hver episode i en run-fil er `[interaksjon ved slutt, return, utfall (success/caught/timeout), lengde, rute
  (short/long/mixed/none)]`.
- `final` har nøklene `greedy`, `sampled` (bare PPO), `greedy@unseen_flip` og `greedy@unseen_rot`. Hver har
  success, failure, timeout, route_long, lengder og per_episode.
- **Seeds:**
  - Trening: 0–9 (hovedkjøringer), 0–4 (Del 3 og probes), 10–19 (bekreftelse), 100–102 (tuning).
  - Evaluering: 10000–10199 (test), 20000–20099 (validering), 30000–30049 (kurver), 40000–40199 (bekreftelse).
- Python 3.13 med NumPy, SciPy, Matplotlib og PyTorch (CPU), og pdflatex for PDF-ene. Kjør skript fra
  `work/code/`, for eksempel `cd work/code && python3 12_stats.py`. Treningen er deterministisk per seed.

## 6. Ordliste
- **Seed:** én uavhengig trening. Resultater oppsummeres *over agenter*, ikke over poolede episoder.
- **Greedy-evaluering:** Q-learning tar argmax, PPO tar handlingen med høyest sannsynlighet. Samplet PPO
  rapporteres separat.
- **Slip:** handlingen byttes tilfeldig (20 % i B–D). En fangst kan derfor være uflaks og ikke et dårlig valg (Del 4).
- **Q\*:** de optimale verdiene fra value iteration (`dp.py`). **Q − Q\*** viser over- eller undervurdering.
- **H1 / H2:** de to forklaringene i Del 3 på at Q-learning valgte kort rute. H1 er maksimeringsbias, H2 er
  utdaterte verdier (stale values). Regelen ga H2, men svakt.
- **Optimistisk Q0:** alle Q-verdier starter på 1 (maks return) i stedet for 0.
- **Eliminasjon:** forklaringen fra Del 5 (Even) på hvorfor optimisme virker. Overvurderte ruter prøves til
  verdien deres faller.
- **Forhåndsregistrert:** planen og beslutningsregelen ble skrevet og hashet før kjøringene. **Post hoc:** valgt
  etter å ha sett resultater. Brief-en skiller mellom disse to.
- **Bekreftelseskjøring:** vinnerne fra Del 3 trent på nytt på helt nye seeds og episoder. Det beskytter mot
  utvelgelse på testdata.
- **Worst seed:** den dårligste av de 10 agentene. Brukes som mål på pålitelighet.

## 7. Regler før du endrer noe
- **Aldri endre** `work/predictions/prediction_sheet.*`, `prediction_sheet_ORIGINAL.*`, `frozen_figures/`,
  `work/code/mazeenv.py` eller de forhåndsregistrerte planene. Hashene står i `FROZEN.txt` og `*.sha256`.
- **Ordgrenser:**
  - Brief: ≤ 2000 ord, målt med `cd work/report && python3 wordcount.py evidence_brief`. Tabeller og
    figurtekster teller ikke. Nå: 1995.
  - Review-record: ≤ 1000 ord, målt med `pdftotext review_record.pdf - | wc -w`. Nå: ca. 985.
  - Merk at `wordcount.py` overskriver `wordcount.txt`, som brief-en viser. Kjør den til slutt for
    `evidence_brief`.
- **Del 5:** Alt som ble delegert til eller gjort av AI, er merket «AI». Det skal ikke fjernes. Oppgaven forbyr
  oppdiktet tilbakemelding fra gruppa («Do not fabricate … peer feedback»). Nye gruppeutsagn kan bare legges inn
  fra et ekte, referert møte.
- **Nye tall** må komme fra et skript som skriver til `work/results/`, og legges inn i `run_all.sh`.
- **Bygg på nytt etter endringer:** `pdflatex` to ganger i `work/report/` og `work/predictions/`. Kopier så PDF-ene
  til `submission/final/`, og bygg zip-en på nytt fra `work/`.

## 8. Spørsmål hvert gruppemedlem bør kunne svare på (Claude kan bruke dem til å teste)
1. Hvorfor laget vi en rutenett-abstraksjon i stedet for Atari MsPacMan?
2. Hvordan er sammenligningen gjort rettferdig? Svaret bør nevne interaksjonsbudsjett, tuningsbudsjett og separate
   evaluerings-seeds.
3. Hvorfor kan ikke return sammenlignes mellom B og C?
4. Hvorfor overfører ikke en tabulær Q-tabell til et nytt kart, og hvorfor «virker» den likevel på D1?
5. Hva er forskjellen på en dårlig handling og et uheldig utfall? Gi et eksempel fra Del 4 (E9).
6. Hvorfor kjørte vi en bekreftelse på nye seeds, og hva viste den?
7. Hvorfor virker optimistisk Q0? Forklar både dekning og eliminasjon.
8. Hvilken påstand svekket vi i Del 5, og hvorfor?
9. Hvilke prediksjoner slo feil (blant annet P1, P3, P5 og P8), og hva lærte vi av dem?
10. Hva ville endret hver av de tre anbefalingene?
