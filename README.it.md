# Ranking azionario diretto e indiretto con il machine learning

### Evidenze dal mercato azionario indiano, 2017–2026

[English version](README.md)

## 1. Panoramica

Questo progetto di ricerca empirica confronta due approcci di machine learning alla selezione azionaria nel mercato indiano. L'approccio diretto prevede i rendimenti futuri delle azioni; quello indiretto stima le valutazioni relative e utilizza gli scostamenti tra valutazione stimata e osservata per ordinare i titoli.

Entrambi gli approcci utilizzano LightGBM, lo stesso insieme di predittori finanziari e lo stesso universo di valutazione finale. L'esperimento analizza inoltre se l'ottimizzazione degli iperparametri orientata al ranking migliori le performance rispetto agli iperparametri di default.

## 2. Domande di ricerca

1. La previsione diretta dei rendimenti produce segnali di ranking e performance di portafoglio migliori rispetto alla valutazione relativa indiretta?
2. L'ottimizzazione degli iperparametri orientata al ranking migliora ciascun approccio rispetto alla configurazione di default?

Il confronto riguarda due approcci completi di ranking azionario, non soltanto due target alternativi, poiché differiscono anche le modalità di addestramento.

## 3. Letteratura e posizionamento della ricerca

L'approccio diretto si ispira alla letteratura sull'asset pricing empirico, in particolare a Gu, Kelly e Xiu (2020) e Fieberg et al. (2023), che studiano il machine learning per la previsione cross-sectional dei rendimenti. Cakici et al. (2023) forniscono inoltre evidenze internazionali.

L'approccio indiretto si ispira a Geertsema e Lu (2023), che stimano multipli di valutazione contemporanei a partire da società comparabili mediante machine learning. Il loro impianto cross-sectional motiva il cross-fitting annuale adottato in questo progetto.

La ricerca adatta queste idee al mercato indiano, alla formazione annuale dei portafogli e a una valutazione comune basata sul ranking. Non costituisce una replica esatta degli studi citati.

## 4. Dati

La fonte principale è **Orbis (Moody's / Bureau van Dijk)**. Vengono utilizzate informazioni sia contabili sia di mercato. Il NIFTY 500 Price Index, convertito in USD, fornisce i rendimenti di mercato necessari per stimare il beta.

| Caratteristica del dataset | Valore |
|---|---:|
| Record iniziali | 20.136 |
| Società distinte iniziali | 8.018 |
| Società dopo consolidamento e deduplicazione | 7.352 |
| Panel bilanciato dopo la pulizia | 66.168 osservazioni società-anno |
| Campione finale di modellazione | 30.821 osservazioni società-anno |
| Società distinte nel campione finale | 4.847 |
| Predittori numerici | 84 |
| Predittori categorici | 3 |
| Predittori totali | 87 |

| Periodo | Date |
|---|---|
| Etichette degli esercizi contabili | 2016–2024 |
| Chiusure contabili allineate | Marzo 2017–marzo 2025 |
| Date annuali di formazione | Giugno 2017–giugno 2025 |
| Anni di formazione per lo sviluppo | 2017–2021 |
| Anni di formazione per la valutazione | 2022–2025 |
| Periodi di detenzione in valutazione | Giugno 2022–giugno 2026 |

Sono mantenuti i bilanci consolidati, dando priorità ai record C1 rispetto ai C2 (cfr. OECD, 2024). Tra record duplicati dello stesso tipo viene mantenuto quello con l'indice originale più basso. I dati annuali associati a chiusure contabili mancanti o incompatibili vengono invalidati. Si assume un ritardo di pubblicazione di tre mesi tra la chiusura di marzo e la formazione dei portafogli a giugno.

Il dataset di modellazione mantiene le osservazioni con capitalizzazione di giugno o prezzo iniziale positivo, indipendentemente dalla disponibilità futura del target.

## 5. Metodologia

### 5.1 Target e segnali di ranking

| | Approccio diretto | Approccio indiretto |
|---|---|---|
| Target di regressione | Rendimento di prezzo in USD nei 12 mesi successivi | Logaritmo del market-to-book di giugno |
| Segnale di ranking | Rendimento previsto | Log M2B previsto meno osservato |
| Interpretazione | Maggiore rendimento di prezzo atteso | Maggiore sottovalutazione relativa stimata |

$$
R_{i,t+12} = \frac{P_{i,t+12}}{P_{i,t}} - 1
$$

$$
y_{i,t}^{indiretto}=\ln\left(\frac{\mathrm{MarketCap}_{i,t}}{\mathrm{BookEquity}_{i,t}}\right),
\qquad s_{i,t}=\widehat{y}_{i,t}-y_{i,t}
$$

Il target indiretto richiede capitalizzazione e patrimonio netto positivi. Un segnale di mispricing positivo indica una potenziale sottovalutazione relativa, non necessariamente uno scostamento dal valore intrinseco.

### 5.2 Feature engineering e addestramento

Gli 87 predittori rappresentano fondamentali contabili, crescita storica, caratteristiche di mercato, classificazioni settoriali e misure relative ai peer. I predittori di mercato utilizzano prezzi e capitalizzazioni fino a marzo; le statistiche settoriali escludono la società analizzata e richiedono almeno cinque peer validi. Le definizioni e gli adattamenti delle variabili sono documentati nel feature dictionary.

Tutte le configurazioni utilizzano LightGBM con gradient boosting e Huber Loss (alpha = 0,9). Non vengono effettuati feature selection preliminare, imputazione, scaling o winsorization. Le variabili categoriche sono gestite nativamente.

Per ogni approccio vengono valutate due configurazioni: iperparametri di default (con obiettivo Huber e impostazioni comuni di riproducibilità) e iperparametri ottimizzati indipendentemente. Optuna utilizza 50 trial TPE per approccio, massimizzando lo Spearman Information Coefficient (IC) medio annuale e includendo il numero di alberi nello spazio di ricerca.

### 5.3 Validazione e valutazione

| Fase | Diretto | Indiretto |
|---|---|---|
| Sviluppo | Quattro validazioni temporali expanding-window (2018–2021) | Cross-validation annuale a cinque fold (2017–2021) |
| Valutazione | Riaddestramento annuale expanding-window (2022–2025), usando rendimenti storici già maturati | Cross-fitting a cinque fold tra società dello stesso anno di valutazione |

Gli iperparametri ottimizzati rimangono fissi durante la valutazione. L'eleggibilità per l'addestramento dipende dal target. I confronti di ranking utilizzano le medesime società valutabili in ciascun anno. Le previsioni indirette sono out-of-fold nella sezione trasversale, anziché previsioni costruite esclusivamente sugli anni precedenti.

### 5.4 Costruzione dei portafogli e metriche

A ogni giugno, i titoli dell'universo comune eleggibile vengono ordinati in cinque portafogli equiponderati sulla base del segnale di ciascun modello. La composizione rimane fissa nei successivi dodici mesi. Il benchmark è l'universo comune equiponderato, **non il NIFTY 500**.

La valutazione riporta MAE, RMSE e R² specifici per target, Spearman IC medio annuale, ICIR (IC medio diviso per la sua deviazione standard campionaria annuale), differenziale Q5–Q1, rendimenti long-only del Q5, CAGR e Information Ratio rispetto al benchmark.

I rendimenti dei portafogli utilizzano i prezzi in USD disponibili, senza imputazioni. Dividendi, costi di negoziazione e costi delle vendite allo scoperto sono esclusi.

## 6. Risultati

Valutazione finale: quattro date annuali di formazione (2022–2025), con detenzione fino a giugno 2026.

| Metrica | Diretto ottimizzato | Diretto default | Indiretto ottimizzato | Indiretto default | Benchmark |
|---|---:|---:|---:|---:|---:|
| Spearman IC medio | **0,1051** | 0,0897 | 0,0424 | −0,0036 | — |
| ICIR | **1,6709** | 1,4184 | 0,4706 | −0,1042 | — |
| Anni con IC positivo | 100% | 100% | 75% | 25% | — |
| Differenziale medio Q5–Q1 | **36,30%** | 36,01% | 17,27% | 5,30% | — |
| Rendimento cumulato Q5 | **364,67%** | 361,12% | 255,75% | 233,11% | 162,96% |
| CAGR | **46,82%** | 46,54% | 37,34% | 35,10% | 27,34% |
| Information Ratio | **2,1767** | 1,8224 | 1,4192 | 1,0961 | — |

Il rendimento cumulato e il CAGR del benchmark si riferiscono all'intero universo eleggibile, non a un quintile. Tutte le statistiche hanno natura descrittiva.

### Rendimenti medi annuali per quintile

![Rendimenti medi annuali per quintile](figures/quintile_returns.png)

### Performance cumulata long-only

![Performance cumulata long-only, valore iniziale 100 USD](figures/cumulative_performance.png)

## 7. Discussione

L'approccio diretto ha ottenuto la migliore capacità di ranking nel campione analizzato. La configurazione ottimizzata ha migliorato IC medio e ICIR rispetto a quella di default, sebbene la differenza di CAGR long-only sia contenuta.

Nell'approccio indiretto emerge una divergenza tra accuratezza della valutazione e capacità di ranking. I modelli indiretto default e ottimizzato ottengono R² aggregati rispettivamente pari a 0,9089 e 0,0399. L'ottimizzazione ha selezionato un solo albero con learning rate ridotto. Un successivo controllo diagnostico ha mostrato una correlazione inversa quasi perfetta tra il mispricing ottimizzato e il log M2B osservato; inoltre il suo IC medio (0,0424) è quasi identico a quello di un semplice segnale basato sui bassi M2B (0,0427).

Il miglioramento dell'obiettivo di ranking, quindi, non implica necessariamente una valutazione relativa più accurata. Dopo aver osservato questi risultati, le scelte originali di ottimizzazione e valutazione sono rimaste invariate. Il confronto con il basso M2B è un controllo diagnostico successivo, non una strategia di portafoglio aggiuntiva definita a priori.

## 8. Limitazioni

- Orbis è un database retrospettivo: l'allineamento contabile e il ritardo di pubblicazione assunto non garantiscono la disponibilità effettiva di ogni informazione alla data di formazione. L'eleggibilità storica dei titoli è approssimata mediante dati di mercato osservati; bias di sopravvivenza o revisione non possono essere esclusi.
- La mancanza di prezzi durante il periodo di detenzione può distorcere i rendimenti realizzati. Le performance mensili si basano sui prezzi disponibili e possono riflettere un sottoinsieme variabile dei titoli, anziché un NAV pienamente replicabile.
- I rendimenti sono rendimenti di prezzo in USD, non rendimenti totali per l'azionista. Gli aggiustamenti per operazioni societarie non sono verificabili indipendentemente; costi e vincoli di liquidità sono esclusi.
- La valutazione comprende solo quattro periodi annuali. Non si dimostra una sovraperformance generalizzabile o statisticamente robusta, né un effetto causale.
- I due approcci differiscono nella modalità di addestramento oltre che nel target: i risultati non sono attribuibili esclusivamente alla scelta del target.

## 9. Struttura del repository

| Notebook | Funzione |
|---|---|
| [01_data_cleaning.ipynb](notebooks/01_data_cleaning.ipynb) | Ispezione, pulizia e costruzione del panel società-anno |
| [02_feature_engineering.ipynb](notebooks/02_feature_engineering.ipynb) | Target e predittori contabili, di mercato e settoriali |
| [03_model_development.ipynb](notebooks/03_model_development.ipynb) | Validazione, ottimizzazione Optuna e configurazioni fisse |
| [04_model_evaluation.ipynb](notebooks/04_model_evaluation.ipynb) | Previsioni, metriche di ranking e backtesting |

## 10. Riproducibilità e disponibilità dei dati

Il progetto utilizza Python, Jupyter, pandas, NumPy, PyArrow (Parquet), SciPy, scikit-learn, LightGBM, Optuna e Matplotlib.

I notebook utilizzano percorsi relativi alla cartella `notebooks/`. Gli utenti autorizzati che dispongono dei dati corrispondenti devono inserire in `data/raw/`:

- `raw.parquet`: esportazione Orbis integrata contenente identificativi, bilanci consolidati, informazioni annuali di mercato, capitalizzazione di giugno e prezzi mensili di chiusura in USD.
- `market_benchmark.parquet`: serie mensile del NIFTY 500 Price Index in USD, con indice temporale e colonna `NIFTY 500 USD`.

Eseguire i notebook da 01 a 04 nell'ordine indicato. Gli output intermedi sono `data/processed/cleaned.parquet`, `data/processed/modelling.parquet` e `data/processed/model_configurations.json`. Le diagnostiche dei trial vengono salvate in `models/optimization_results.parquet` e le previsioni finali per singola società in `results/out_of_sample_predictions.parquet`.

**Disponibilità dei dati:** i dati Orbis e i derivati a livello di singola società sono proprietari e non sono distribuiti con il repository. La riproduzione indipendente richiede l'accesso autorizzato ai dati sottostanti e le corrispondenti definizioni di esportazione. Il codice e i risultati aggregati pubblicati documentano l'implementazione, ma non consentono una replica indipendente completa in assenza di tali input.

## 11. Riferimenti bibliografici

- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *The Review of Financial Studies*, 33(5), 2223–2273. [DOI](https://doi.org/10.1093/rfs/hhaa009)
- Geertsema, P., & Lu, H. (2023). Relative Valuation with Machine Learning. *Journal of Accounting Research*, 61(1), 329–376. [DOI](https://doi.org/10.1111/1475-679X.12464)
- Fieberg, C., et al. (2023). Machine learning techniques for cross-sectional equity returns' prediction. *OR Spectrum*, 45, 289–323. [DOI](https://doi.org/10.1007/s00291-022-00693-w)
- Cakici, N., Fieberg, C., Metko, D., & Zaremba, A. (2023). Machine learning goes global: Cross-sectional return predictability in international stock markets. *Journal of Economic Dynamics and Control*, 104725. [DOI](https://doi.org/10.1016/j.jedc.2023.104725)
- OECD (2024). *OECD Capital Market Review of Spain 2024*, Annex A. [DOI](https://doi.org/10.1787/478ec2f5-en)
- Staňková, V. (2024). (Out)smart the Peer Group in Market Comparison: Building Business Valuation Multiples by Machine Learning. European Journal of Business Science and Technology, 10(2), 156–172. [DOI](https://doi.org/10.11118/ejobsat.2024.011)
