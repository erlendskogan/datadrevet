# CLAUDE.md – IT3212 Assignment 4 (gruppe 50): Q-learning vs PPO

Mappen inneholder hele assignment 4 i IT3212 Datadrevet programvare (NTNU, høst 2026). Gruppe 50 består av Eira,
Jesper, Erlend, Even og Synne. Del 1 (prediksjonsarket) hadde frist 13.11.2026. Resten har utvidet frist 04.12.2026 (opprinnelig 30.11), og ligger i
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
  | Drift under usikkerhet | Q-learning med optimistisk Q0 = 1, gitt minst ca. 70k interaksjoner; under det er ingen godt nok støttet (forhåndsregistrert lavbudsjett-test: PPO med entropi 0.1 ble tatt i 6.1 % ved 25k, grense 5 %; ved 50k besto PPO i snitt, men 4 av 20 seeds lå under 0.9). 40-seed-test: feilrate uavgjort, 0/50 mot 2/50 feilede seeds |
  | Etter miljøendring | Ingen av dem er godt nok støttet, og ingen reserveløsning: forhåndsregistrert D3-test trakk tilbake PPO med entropi 0.1 (0.0001 suksess) |
- **Mekanismen** (Del 3 og Del 5):
  - Med Q0 = 0 blir verdiene på ruten der utforskningen sjelden når frukten, liggende for lavt («stale values», H2).
    Agenten lærer ruten der tilfeldig utforskning faktisk når frukten («reward coverage»), ikke ruten den besøker mest:
    i de første 10k går tunede agenter oftere inn på lang rute (146 mot 111 episoder) men når frukten der sjeldnere
    (4 mot 18); «flest suksesser» forutsier endelig rute i 70 av 76 agenter (`results/route_origin.json`, post hoc).
  - Med Q0 = 1 starter alle verdiene for høyt. Den grådige policyen prøver da den risikable korte ruten om igjen,
    helt til verdien har falt under den lange rutens. Det kaller vi eliminasjon.
  - Dekningen kommer altså av eliminasjon, ikke av mer ε-utforskning. Se `results/review_update_counts.json`.
  - «Reward coverage» er bekreftet forhåndsregistrert på 80 nye seeds (65/71), og D3 (helt nytt kart) viser at ingen agent
    overfører (0.003 og 0.006). Se `results/final_round.json`.

## 2. Leserekkefølge
1. `submission/final/IT3212_A4_Group50_evidence_brief.pdf`. Kilden er `report/evidence_brief.tex`. Les
   Summary, deretter Del 6-tabellen og så Del 2–4.
2. `submission/final/IT3212_A4_Group50_prediction_annotations.pdf` (kilde: `report/annotations.tex`), som viser hvilke frosne prediksjoner som slo til (20 av 38 støttet).
3. `submission/final/IT3212_A4_Group50_review_record.pdf` (Del 5). Den bygger på møtereferatet
   `Assignment4Møte.pdf`, som er det riktige referatet.
4. `submission/final/IT3212_A4_Group50_AI_assistance.md`, som viser hva AI-en gjorde og hva gruppa godtok.
5. Koden ved behov. Start med `work/code/mazeenv.py`, `agents.py` og `runlib.py`, deretter `work/run_all.sh`.

## 3. Del for del: hvor svaret står og hvor det er svakest
| Del | Hvor | Svakeste punkt (fra uavhengige AI-gjennomganger, estimat ca. 128/150 totalt) |
|---|---|---|
| 1 Prediksjoner (30) | `work/predictions/prediction_sheet.pdf` (frosset), `FROZEN.txt` | AI formaliserte gruppas utkast og foreslo tersklene; de første kjøringene er fra 11.11 kl. 09:49 (arket ble frosset 09:48), så hvis arket ble lastet opp på Canvas etter det, er det hashen i `FROZEN.txt` (tatt mens `runs/` var tom) som beviser at prediksjonene kom først |
| 2 Settings (20) | brief Del 2, tabell 2, figur 2–4, `results/part2_summary.json` | tabellene er tette. Budsjettet er nå også testet: 400k i stedet for 100k endrer ingen Q-learning-rute (`15_long_budget.py`) |
| 3 Mekanismer (20) | brief Del 3, tabell 3–4 og 7, `results/part3_summary.json`, `diagnostic.json`, `diagnostic_power.json` | mange probes er post hoc (merket). Løst 02.12: diagnosens styrke (forhåndsregistrert 80+80 seeds, 22/80 mot 22/80, d = 0.00 [−0.14, 0.14]); mekanismen omformulert til «reward coverage» (`14_route_origin.py`) |
| 4 Episoder (20) | brief Del 4, tabell 5 og 11, `results/part4_episodes.json` | E9 er bare så vidt «surprising» (start 0.84), men det er den mest sikre Q-learning-fangsten som finnes: ingen av 248 fangster var på lang rute. Forklart i tabell 5 |
| 5 Review (30) | `report/review_record.tex`, bygget på `Assignment4Møte.pdf` | testen fra 5.3 ble kjørt etter møtet (post hoc); 5.1-utfallet er ikke formelt vedtatt i referatet, men brukes videre i 5.4 |
| 6 Anbefalinger (30) | brief, tabell 6 | forklarbarhet er ikke testet med mennesker; vinneren for usikkerhet ble funnet post hoc (men er bekreftet på nye seeds); «best worst seed» hviler på én PPO-seed (svekket etter Del 5) |

## 4. Kart over filene
- `Assignment 4.pdf`: oppgaveteksten. `Assignment4Møte.pdf`: det fullstendige referatet fra review-møtet 30.11 (kopi i
  `report/review_minutes_2026-11-30_NO.pdf`).
- `README.md`: kort status (norsk). `work/README.md`: reproduksjon, en tabell over alle skript, og seeds (engelsk).
- `work/code/`: skriptene er nummerert i kjørerekkefølge. `run_all.sh` kjører alt (ca. 45–50 min på CPU).
  - `mazeenv.py` (miljø), `agents.py` (Q-learning/Double Q, PPO), `runlib.py` (trening og evaluering),
    `common.py` (settings, budsjett, seed-lister), `dp.py` (value iteration, Q*), `analysis_lib.py` (lasting, CI).
  - `01` tuning, `02` hovedkjøringer, `03` Del 3, `09*` diagnose og probes (`09f` = styrkeutvidelsen), `10` bekreftelse, `12` statistikk, `14` ruteopphav, `15` 400k-budsjett, `16` tre forhåndsregistrerte slutt-tester (`final_round_plan.md`), `17` D3-test av reserveløsningen (`d3_fallback_plan.md`), `18` lavbudsjett-test (`low_budget_plan.md`),
    `13` sjekken fra Del 5, `04/06/07/08/11` tabeller, figurer og prediksjonsscoring.
- `work/runs/<gruppe>/`: én agent per fil.
  - `<algo>_<setting>_s<seed>[_tag].json.gz` inneholder config, versjoner, alle treningsepisoder, kurve og
    evaluering.
  - `_model.npz` inneholder Q-tabell og telling (Q-learning) eller vekter (PPO).
  - `_traces.json.gz` finnes bare i `runs/main`, med hvert evalueringssteg.
- `work/results/`: alle tall i rapportene kommer herfra (`*.json`). `*.log` er de rå kjøreloggene.
- `work/predictions/`: det frosne arket med hasher og forhåndsregistrerte planer (`*_plan.md` +
  `.sha256`).
- `report/` (utenfor `work/`, leveres ikke): LaTeX-kilder, `tables/` og `wordcount.py`. Skriptene 04/06/07/11 skriver tabellene til `work/report/tables/`; kopier dem til `report/tables/` før bygging.
- `work/figures/`: alle figurer. Hver figurtekst i brief-en har en `Source:`-linje.
- `submission/final/`: det som leveres: PDF-ene (byggede kopier, rediger kildene i `work/`) og
  `IT3212_A4_Group50_code_and_records.zip` (hele `work/` som `code_and_records/`, bygges på nytt etter endringer).

**Historiske eller forvirrende filer** (ikke en del av svaret):
- `submission/REVIEW_MEETING_GUIDE.md` og `report/REVIEW_MEETING_GUIDE.md`: agenda fra før møtet. Den nevner
  `[TEAM]`-felt som er fjernet.
- `report/review_record_premeeting_draft.tex`: AI-kandidatene fra før møtet (dokumentasjon for AI-loggen, rad 9).
- `report/review_conflicts.md`: logg over uenigheter mellom AI-reviewerne.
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
  - Trening: 0–9 (hovedkjøringer), 0–4 (Del 3 og probes), 10–19 (bekreftelse), 100–102 (tuning), 200–279 (styrkeutvidelsen), 300–339, 400–479 og 500–519 (slutt-testene; evaluering 50000–50199 og 60000–60199).
  - Evaluering: 10000–10199 (test), 20000–20099 (validering), 30000–30049 (kurver), 40000–40199 (bekreftelse).
- Tallene ble laget med Python 3.13; på Erlends maskin brukes `.venv` i repo-roten (Python 3.14, NumPy 2.4.3, PyTorch CPU),
  der lagrede Q-learning-kjøringer reproduseres eksakt. Kjør skript fra `work/code/`, for eksempel
  `cd work/code && ../../../.venv/bin/python 12_stats.py`. pdflatex er installert. Treningen er deterministisk per seed.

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

## 7. Regler før du endrer noe (oppdatert 02.12.2026 etter beskjed fra gruppa)
- **Det eneste som er låst, er det som ble satt i stein i Del 1** og allerede er levert: `work/predictions/prediction_sheet.*`,
  `prediction_sheet_ORIGINAL.*`, `frozen_figures/`, `FROZEN.txt` og `work/code/mazeenv.py` (hashene står i `FROZEN.txt`).
  Alt annet kan forbedres.
  - Merk konsekvensene: endres en forhåndsregistrert plan (`*_plan.md` + `.sha256`), kan brief-en ikke lenger kalle den
    forhåndsregistrert. Nye planer kan skrives og hashes før nye kjøringer.
- **Møtereferatet:** `Assignment4Møte.pdf` er det riktige og fullstendige referatet fra møtet 30.11. Del 5 bygger på det.
  `report/review_minutes_2026-11-30_NO.pdf` er en kopi av det. En tidligere, ufullstendig eksport (som sluttet midt i 5.2
  og manglet 5.4) ligger bare i git-historikken og skal ikke brukes.
- **AI-merking i Del 5:** Gruppa jobbet tett med AI, men beslutningene og diskusjonen i 5.1–5.4 er gruppas egne (se referatet).
  Ikke merk punktene som AI-laget. AI-bistanden dokumenteres i `submission/final/IT3212_A4_Group50_AI_assistance.md`, og den må være korrekt, fordi
  oppgaveteksten krever en slik logg.
- **Fra oppgaveteksten (ikke Claude-regler):** Ikke dikt opp kjøringer, prediksjoner, observasjoner eller utsagn fra
  gruppemedlemmer («Do not fabricate runs, predictions, peer feedback, or observations»). Gruppeutsagn i recorden skal
  komme fra referatet.
- **Ordgrenser (fra oppgaveteksten):**
  - Brief: ≤ 2000 ord, målt med `cd report && python3 wordcount.py evidence_brief`. Tabeller og
    figurtekster teller ikke. Nå: 1983.
  - Review-record: ≤ 1000 ord, målt med `pdftotext review_record.pdf - | wc -w`. Nå: 985.
  - Merk at `wordcount.py` overskriver `wordcount.txt`, som brief-en viser. Kjør den til slutt for
    `evidence_brief`.
- **Nye tall** må komme fra et skript som skriver til `work/results/`, og legges inn i `run_all.sh`.
- **Bygg på nytt etter endringer:** `pdflatex` to ganger i `report/` (brief, review record og annotasjoner; utenfor `work/`, figurene hentes fra `../work/figures/`). Kopier så PDF-ene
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
8. Hvilken påstand svekket vi i Del 5, og hvorfor? (Svar: «best worst seed» for optimistisk Q0; den hviler på én av ti PPO-seeds.)
9. Hvilke prediksjoner slo feil (blant annet P1, P3, P5 og P8), og hva lærte vi av dem?
10. Hva ville endret hver av de tre anbefalingene?
