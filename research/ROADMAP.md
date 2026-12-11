# Research roadmap — V6–V10

Project: Trustworthy AI Decision Support under Imperfect Data
Date: 2026-12-11 | Status: proposed protocol; V1–V5 exploratory foundation.
Working title: Beyond Uncertainty: Impact-Aware Data Verification for Trustworthy Decision-Making under Limited Resources.

## Research questions
- RQ1: At a fixed verification budget, can decision-aware verification improve top-k reference recovery more than uncertainty, distance-to-threshold and published comparable baselines?
- RQ2: Which observable provenance and uncertainty signals identify stable but incorrect decisions, and do they add value beyond threshold distance?
- RQ3: How sensitive are gains to corruption, distribution shift, verification error, heterogeneous cost and capacity?
- RQ4: Do results transfer to real household survey covariates with explicitly simulated corruptions and a declared reference ranking?

## Milestones and acceptance gates
| Version | Implementation | Research and manuscript deliverable | Gate |
|---|---|---|---|
| V5 archive | Freeze existing code/results and exact commit | Methods and exploratory evidence | Verify hashes, test log and figure lineage |
| V6 | Verification simulator; fixed-capacity reranking; random, threshold, entropy, reversal; expected decision-loss reduction; adaptive/cost-aware methods | Formal problem, algorithm pseudocode, initial experiments, budget curves | No leakage; fair same-budget comparisons; recovery after correction |
| V7 | Provenance-aware risk, ablations, stable-error diagnostics, explanations | Component and failure analysis, subgroup and compute diagnostics | Evaluate negative results and alternative explanations |
| V8 | Survey adapter, legal data access and documented transformations | Dataset section, external benchmark with injected errors | No restricted data in Git; no real eligibility claims |
| V9 | Reproduce comparable published baseline(s), scale tests, locked confirmatory runs | Final tables, figures, paired uncertainty intervals and statistical analysis | Freeze configuration before evaluation; no post-hoc tuning on final test |
| V10 | Reproduction command, environment lock, archived artifact | Complete manuscript, independent review and venue-specific checks | Every empirical claim traceable; authors verify all content |

## Scope and caveats
The current ranking is a declared synthetic priority rule, not a validated welfare or eligibility policy. Verification initially reveals reference income and housing only; no reference outcomes are available to the acquisition algorithm. Human verification is simulated, not an observed field study. Real-data experiments require permitted access and citation. The intended contribution is a hypothesis, not a novelty claim until literature and comparative evidence establish it. UI/API/deployment remain optional after the paper.

## Definition of done for each experimental milestone
1. Record question, hypothesis, comparator, metrics and configurations before running.
2. Save code version, seeds, commands, dependencies and test log.
3. Preserve raw aggregates and failures; never overwrite prior runs.
4. Generate figures and tables from the stored results via scripts.
5. Record interpretation, limitations and manuscript changes in the claim register.
6. Commit public-safe artifacts; keep restricted records and blinded drafts out of the public repo.
