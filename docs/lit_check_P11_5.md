# P11.5 literature check (2026-12-21)

Time box: one day; this took part of it. README text only; no experiment, result, claim status or locked file was changed (DEC-90).

How it was done: about 14 web searches and 12 page fetches on 2026-12-21. Most fetches read the abstract page only, so a statement below marked "abstract only" was not checked against the full text. A search is not proof that nothing exists.

## 1. Bottom line

- I found no paper that does what Claim 1 (a probe bench with elapsed-time and flight-class-residualized health targets, controls and planted shortcut models) or Claim 3 (a precondition-gated, abstaining audit with a per-flag validity status on real fleet data) describes. Several adjacent papers exist (section 3). The README says "I did not find", not "no one has done".
- Claim 2 (collateral erasure) has two readings. (a) "Removing a confound can destroy task signal" is not new: the LEACE paper discusses collateral damage, and it is discussed for INLP. (b) Measuring that against ground-truth component health on N-CMAPSS is this project's version. In the final result Claim 2 is NOT SUPPORTED (CR and CE are defined for 0 of 8 variants), so the README does not present it as a delivered contribution.
- Claim 4 (service) is an engineering claim. I did not search for it as a novelty claim and the README makes none.
- Five references in CONTEXT section 14 need a wording or detail fix (section 2): Mamba-attention (title and year), the Jamba-1.5 Mamba-1 versus Mamba-2 statement (not verified), what Paulo et al. test, CaMBRAIN (an EEG paper), and the LiteInception split (grouping not stated in the text read). DACL-Mamba was not found. ADARUL, GRADA and BD-GPF were not checked.

## 2. Verification of the cited-work table (CONTEXT section 14)

Confirmed on the page named (abstract page unless stated):

- Samba (Ren et al.): arXiv 2406.07522, ICLR 2025; combines Mamba with sliding-window attention.
- Jamba-1.5: arXiv 2408.12570 (Aug 2024). The abstract page does NOT say that Mamba-1 beats Mamba-2 in hybrids; CONTEXT section 5.2 says a report found that. Not verified; not repeated in the README.
- Paulo, Marshall, Belrose: arXiv 2404.05971, "Does Transformer Interpretability Transfer to RNNs?" (April 2024). The methods it tests (abstract) are contrastive activation addition, the tuned lens and eliciting latent knowledge, on Mamba and RWKV. It supports "interpretability methods can work on Mamba", not linear probes of an SSM state against ground-truth health.
- LEACE: Belrose et al., arXiv 2306.03819.
- GRL domain-adversarial RUL: da Costa et al., arXiv 1907.07480; CADA (Ragab et al., IEEE Trans. Industrial Informatics, 2022); TACDA, arXiv 2512.02610 (abstract page gives no date).
- PC-MambaSDE: arXiv 2606.01894 (1 Jun 2026), KDD '26; C-MAPSS and N-CMAPSS; its latent state is split into a health index and a dynamics vector.
- Bidirectional Mamba with causal discovery: Li, Zhu, Luo, Ke, Sensors 2025, 25(11), 3429.
- CM-Mamba: Zhang et al., Advanced Engineering Informatics 69 (Jan 2026), article 103817.
- "MambAtt": the real title is "Mamba-attention: A self-supervised framework for efficient remaining useful life prediction", Han, Kwon, Yoon, Reliability Engineering and System Safety vol. 265 (2026), on C-MAPSS. CONTEXT says 2025 and "MambAtt".
- Concept bottleneck prognostics: Forest, Rombach, Fink, Information Fusion, Dec 2025 (arXiv 2405.17575). Degradation modes as concepts on N-CMAPSS.
- NGAFID: Yang and Desell, arXiv 2210.07317; NGAFID-MC: Yang, LaBella, Desell, arXiv 2110.03757 (AAAI/IAAI 2022); long-micro cascading: arXiv 2603.22885.
- LiteInception: arXiv 2604.01725 (2 Apr 2026). The page read states a stratified 8:2 train/test split and does not say it is grouped by aircraft or event. Written in the README as "grouping not stated in the text read".
- CaMBRAIN: arXiv 2605.28792 is an EEG paper (real-time continuous EEG inference with causal state space models). The abstract says the hidden state keeps long-range context for streaming. The appendix "A.4 Streaming-Parallel Equivalence" was listed but its body was not read. Cited for streaming causal SSM inference only.

Not verified (not found, or not re-checked today):

- DACL-Mamba (Meas. Sci. Technol., 2026): not found in one targeted search; left out of the README.
- ADARUL, GRADA (2026), BD-GPF (2026): not checked.
- Gu and Dao 2023, Dao and Gu 2024, Hewitt and Liang 2019, Ganin and Lempitsky 2015, Roy and Vetterli 2007, Romano et al. (APS 2020, CQR 2019), Angelopoulos et al. (RAPS), Sundararajan et al. 2017: well known, not re-checked. Check venue and year before a formal reference list.

## 3. Adjacent items (not in CONTEXT section 14)

Read level in brackets.

1. arXiv 2611.11633, an interpretable fuzzy tree for turbofan RUL with a per-component diagnostic layer [abstract and intro snippet]. It states that probing latent features of deep RUL models commonly reveals correlation with remaining life rather than with a component's state. Its own method fits health leaves to physical targets (supervised). I did not check what it cites for that statement.
2. "Beyond Cycle Count: Sensor-Based Maintenance Warnings for Simulated Turbofan Engines", P. Talur, IJSCAR vol. 3 issue 4, 2026 [first 100k characters]. Random forests on tiny-N-CMAPSS with four input sets. The "beyond elapsed time" question at the input level.
3. Zenodo record 21281080, audited conformal calibration for RUL on N-CMAPSS [search snippet only; authors not seen]. Adjacent to the conformal part of the grounding layer. Read it before naming it in a paper.
4. arXiv 2607.01986, liquid latent state dynamics for turbofan degradation [abstract page]. Built-in disentanglement of degradation and condition, not a post-hoc audit.
5. arXiv 2612.26318, CIFT [snippet]. Erasing a confound can discard diagnostic signal when finding and confound share structure; compares with LEACE. Not prognostics.
6. arXiv 2612.16903, "Probe Hygiene" [snippet]. Probe validity and erasure with leakage checks in language models.
7. arXiv 2611.12702, Fisher-Glass learning [snippet]. Audits that freeze fitted nuisance probes before evaluation; the same discipline as freezing thresholds before the clean audit. Not aviation.
8. arXiv 2610.37563, Pneuma, a commercial-aircraft predictive-maintenance benchmark [snippet]. Context for the data landscape.

## 4. Where the text went

The positioning text is in `README.md` (sections "The four claims" and "Related work"). Items 4 to 8 of section 3 are not in the README.
