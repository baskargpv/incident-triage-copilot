# Architecture

```mermaid
flowchart LR
    gen[generate.py<br>synthetic tickets] --> inc[(incidents.csv)]
    gen --> truth[(ground_truth.csv)]
    gen --> kb[(causes.csv<br>knowledge base)]
    inc --> emb[embed.py<br>MiniLM or TF-IDF]
    emb --> clu[cluster.py<br>KMeans, 15]
    clu --> rc[rootcause.py<br>fix-once ranking]
    lab[label.py<br>offline or cached Claude] --> rc
    rc --> dfl[deflect.py<br>stated assumptions]
    inc --> tri[triage.py<br>vote, title match, escalate]
    kb --> tri
    rc --> app[Streamlit app]
    dfl --> app
    tri --> app
    truth -. scoring only .-> ev[evaluate.py]
    clu -.-> ev
    tri -.-> ev
    ev --> app
```

Ground truth is read only by the evaluation.
