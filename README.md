# Incident Triage and Root-Cause Copilot

A personal portfolio prototype on **synthetic ITSM data**. It is not a production system and contains no employer data.

**Live demo:** https://incident-triage-copilot.streamlit.app

![Demo: root causes, deflection estimate and triage](docs/demo.gif)

## Problem
IT support teams drown in repeat incidents. Volume stays flat because the same root causes keep coming back, and agents spend time on tickets an assistant could resolve. This prototype finds the repeat root causes in a year of tickets, estimates what self-service could take off the queue, and triages a new ticket with the past incidents as evidence.

## Result, briefly
On 7,519 synthetic incidents:
- **Root causes:** 15 clusters. The three biggest consistent ones are access changes, broken user profiles and under-sized desktops.
- **Deflection:** 601 tickets (8.0%) in the default scenario, which rests on assumed rates.
- **Triage on unseen wordings, MiniLM:** with title only, 49% correct (87% when it answers); a keyword match on article titles gets 56%. With a description, 76%, which is optimistic. [Details](#triage-evaluation).

## Run it
Needs Python 3.11 or newer. No API key.
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[app]"
streamlit run app/Home.py
```
The root-cause and deflection pages use saved MiniLM clusters. Triage uses a weaker TF-IDF fallback until you download the MiniLM model once:
```bash
python -c "from itc.embed import MiniLMEmbedder; MiniLMEmbedder(download=True)"
```

## How it works
See the [architecture diagram](docs/architecture.md).
1. A seeded generator writes a year of tickets, a small knowledge base and a hidden ground truth.
2. Tickets are embedded (MiniLM, or TF-IDF) and grouped with KMeans.
3. Clusters are ranked by what one fix would cover. Clusters closed in many different ways are flagged instead.
4. The deflection estimate applies visible, adjustable assumptions to eligible clusters.
5. Triage matches a new ticket to past ones, and escalates when the match is weak.
6. Ground truth is used only to score the result.

| Root causes | Deflection | Triage |
|---|---|---|
| ![Root causes](docs/root-causes.jpg) | ![Deflection](docs/deflection.jpg) | ![Triage](docs/triage.jpg) |

## How it relates to my work
I have worked on reducing repeat incidents by clustering tickets with AI tools and reviewing root causes, and on piloting a self-service agent. This project rebuilds those ideas from scratch on invented data. None of its numbers describe that work.

## Limitations
- Everything is synthetic, so no number here predicts performance on real tickets.
- The knowledge base and the tickets come from the same generator.
- The number of clusters (15) is given; on real data it would be unknown.
- Cluster names are the most common ticket title. The optional Claude naming step has not been run against the real API.
- There is no ticketing-system integration, monitoring or access control.

## Develop
```bash
pip install -e ".[dev,app]"
python -m itc.generate --seed 42 --out data/synthetic   # regenerate the data
python -m itc.rootcause --backend minilm                # rebuild clusters
python -m itc.evaluate --backend minilm                 # and --backend tfidf
ruff check . && pytest -q
```
See the [data card](docs/schema.md).

## Deploy on Streamlit Community Cloud
Create an app from the repository with main file `app/Home.py` and Python 3.11. `requirements.txt` installs a CPU build of PyTorch. To use MiniLM there, add `ITC_ALLOW_DOWNLOAD = "1"` in the app's secrets. The live demo was deployed this way.

## Clustering results (synthetic data, seed 42)
KMeans with 15 clusters, scored against the hidden root cause with adjusted Rand index (ARI, 0 is chance, 1 is exact) and purity. 7,519 tickets.

| Text and evaluation | MiniLM ARI | MiniLM purity | TF-IDF ARI | TF-IDF purity |
|---|---|---|---|---|
| All rows, short + description | 0.50 | 0.70 | 0.84 | 0.92 |
| All rows, short description only | 0.24 | 0.45 | 0.17 | 0.39 |
| Held-out wordings, short only (mean of 5 splits) | 0.25 | 0.45 | 0.26 | 0.45 |

On held-out wordings, naming each cluster from training tickets and applying that name to unseen wordings is right for 30% (MiniLM) and 24% (TF-IDF) of tickets. Full output is in `data/synthetic/cluster_metrics_*.json`.

### Where it misses
- **Unseen wordings are the real weakness.** The strict scores are low. This clustering is useful for exploring a backlog, not for classifying new tickets on its own.
- **The high TF-IDF score is not a win to quote.** `description` sentences are drawn from a per-cause pool, so shared words largely give away the cause. Real tickets would not be this tidy.
- **Short titles carry little signal.** Dropping `description` roughly halves MiniLM's ARI.
- **Merged causes (MiniLM, short + description).** The largest group of policy change tickets (RC11, 46%) lands in the missing-access (RC08) cluster, and of unneeded-desktop tickets (RC12, 32%) in the power-policy (RC07) cluster. One mixed cluster, only 23% pure, draws in address-pool (RC01) and patch-regression (RC15) tickets.
- **Merged causes (TF-IDF).** How-to questions (RC13) and transient blips (RC14) share one cluster.
- **Vague tickets** ("Unable to connect") are hard by design. Excluding them raises MiniLM ARI from 0.50 to 0.58.
- **k = 15 is given.** It matches the number of generated causes; on real data it would be unknown.

## Root-cause view
The app needs no API key and no model download: it reads the MiniLM cluster assignments in `data/synthetic/clusters.csv` (rebuild with `python -m itc.rootcause --backend minilm`).

On seed 42, the three biggest consistent clusters, by resolution hours and also by tickets, are:

| Cluster (offline label) | Tickets | Resolution hours |
|---|---|---|
| Access change needed for a technical account | 707 | 33,753 |
| Temporary profile loaded, files and settings missing | 635 | 26,305 |
| Desktop too slow for large spreadsheet models | 522 | 24,105 |

- **Upper bound.** A fix will not necessarily remove every ticket in a cluster.
- **Calendar time.** Resolution hours include waiting and are not agent effort.
- **Mixed clusters are excluded.** Three clusters, including the largest (1,020 tickets), were closed in too many different ways to have one fix. The rule is that under 70% of tickets use the three most common actions. The threshold was chosen after comparing with the synthetic ground truth, so it may not carry over to other data.
- **The flag is not complete.** One unflagged cluster is only about two-thirds a single cause.
- **Labels.** By default a cluster is named after its most common ticket title, typos included. `python -m itc.label --llm` asks Claude for a name, summary and suggested fix per cluster and caches them in `data/cache/cluster_labels.json`. It costs money and needs `ant auth login   # or set ANTHROPIC_API_KEY`, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart. It has not yet been run against the real API.

## Deflection estimate (illustrative)
A cluster counts if at least 60% of its tickets were closed by a fix a user could do with an assistant and it is not mixed. Critical tickets are excluded. All rates are assumptions you can change in the app.

| Default scenario (seed 42, 12 months) | Value |
|---|---|
| Eligible tickets | 2,004 of 7,519 |
| Deflected at an assumed 30% resolution rate | 601 (8.0% of all tickets) |
| Agent hours at an assumed 20 minutes per ticket | 200 |
| Cost at an assumed USD 30 per hour | USD 6,012 |

Against the synthetic ground truth, 82% of the tickets counted as eligible really are, and the rule finds 49% of all truly eligible tickets (non-critical only). One weakness: a cluster of monitoring alerts that resolve by themselves is counted, although no user would raise them with an assistant.

## Triage copilot
`python -m itc.triage "Screen stays black after I sign in"`, or the Triage page in the app.

Each past ticket is matched to a knowledge-base article from its closing note and resolution action (ground truth is not read). A new ticket takes a similarity-weighted vote of its 15 closest past tickets. If the ticket has no description, the vote is blended with how well its title matches each article title. It escalates if the closest one is too far away or less than half the vote agrees. Otherwise it suggests self-service or a team, using the same self-service fix list as the deflection estimate.

On 10 tickets hand-written before the logic (8 in scope, 2 out of scope):

| Backend | In-scope root cause correct | Out-of-scope escalated |
|---|---|---|
| MiniLM | 7 of 8 | 2 of 2 |
| TF-IDF fallback | 7 of 8 | 1 of 2 |

- **Ten tickets are a smoke test, not an accuracy figure.** They were written by someone who knew the causes. Phase 6 measures accuracy on held-out wordings.
- **Matching past tickets to articles** agrees with the ground truth for 84% (MiniLM) and 82% (TF-IDF) of tickets. This is optimistic: the knowledge base and the closing notes come from the same generator.
- **Thresholds are set by hand** and were not adjusted after seeing the 10 tickets.
- **The fallback is weak out of scope.** It routes "coffee machine is leaking" as an IT problem.
- **No LLM reasoning.** Triage runs without any API call.

## Triage evaluation
Whole ticket wordings are held out, and only training tickets are indexed. Values are the mean over 5 splits, with the lowest and highest split in brackets. Because the held-out share is rounded up within each cause, about a third of tickets are held out, not the 20% asked for.

| Measure | MiniLM, short only | MiniLM, short + description | TF-IDF, short only | TF-IDF, short + description |
|---|---|---|---|---|
| Root cause correct (escalations count as wrong) | 49% (39-59) | 76% (72-79) | 38% (31-46) | 91% (90-92) |
| Root cause correct when it answers | 87% (80-97) | 87% (85-90) | 71% (55-78) | 97% (96-99) |
| True cause in top 3 | 83% (79-88) | 91% (89-92) | 75% (64-87) | 97% (96-99) |
| Escalated (abstained) | 44% (37-51) | 13% (11-17) | 46% (41-50) | 6% (5-7) |
| Deflection precision | 85% (74-99) | 82% (78-87) | 79% (69-88) | 85% (82-87) |
| Deflection recall | 51% (33-63) | 62% (56-67) | 44% (38-51) | 66% (65-67) |
| Before the title match (similar-ticket vote only) | 29% (23-35) | 74% (69-78) | 17% (11-25) | 89% (89-90) |
| Baseline: keywords from article titles | 56% (40-69) | 56% (44-64) | 56% (40-69) | 56% (44-64) |

- **On titles alone, triage still does not beat a keyword match.** Blending in the article titles raised it a lot, but the baseline remains ahead. Triage is right far more often when it does answer, and it escalates the rest; the baseline always answers.
- **With descriptions the numbers are much higher, but optimistic.** Description sentences come from a per-cause pool shared by training and held-out wordings. TF-IDF benefits most, so its lead there is not evidence that it is better.
- **How the blend was chosen.** The idea came from seeing the baseline win on splits 0 to 4. Its weight was picked on training wordings only and scored on splits 100 to 104. Choosing it separately inside each split gave 47% for MiniLM on titles, close to the fixed setting reported here. All splits draw on the same 98 wordings, so this is not a fully untouched test.
- **The blend weight (0.8) is the largest value tried**, so the titles may deserve even more weight.
- **Deflection precision** is the share of "offer self-service" decisions whose true cause is marked self-service eligible.
- **Baseline:** picks the knowledge-base article whose title shares most words with the ticket.
- **Limits:** synthetic data from one generator. The knowledge base was written alongside the tickets, which helps both triage and the baseline.

Reproduce with `python -m itc.evaluate --backend minilm` and `--backend tfidf`.
