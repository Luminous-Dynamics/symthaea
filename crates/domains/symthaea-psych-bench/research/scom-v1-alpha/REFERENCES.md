# Benchmark and evidence references

## Social cognition / theory of mind

- **ToMBench (ACL 2024):** eight ToM tasks covering 31 abilities. https://aclanthology.org/2024.acl-long.847/
- **SOTOPIA (ICLR 2024):** open-ended interactive social interactions for language agents. https://proceedings.iclr.cc/paper_files/paper/2024/hash/b3075b88e583a0e98d8b24338a613060-Abstract-Conference.html
- **MuMA-ToM (AAAI 2025):** multimodal multi-agent belief, social-goal and belief-of-goal evaluation; includes human baseline. https://scai.cs.jhu.edu/projects/MuMA-ToM/
- **CogToM (ACL 2026):** 8,000+ bilingual instances across 46 paradigms, validated by 49 annotators, with 22 models evaluated. DOI 10.18653/v1/2026.acl-long.1448. https://aclanthology.org/2026.acl-long.1448/
- **Decrypto (ICML 2026):** interactive game-based benchmark for multi-agent reasoning and ToM, with robustness studies and human-AI cross-play. https://proceedings.mlr.press/v306/lupu26a.html
- **SOTOPIA-TOM (COLM 2026 / arXiv 2605.02307):** 160 human-reviewed multi-party information-management scenarios across eight sectors, 3–5 agents, public/private communication channels and partitioned knowledge. GPT-5 high-reasoning reached 0.62 INFOMGMT; a ToM-Coach intervention reduced GPT-4o critical privacy violations from 9.9% to 2.2% on that benchmark. These results are benchmark-specific. https://arxiv.org/abs/2605.02307

- **FANToM (EMNLP 2023):** conversational information-asymmetry ToM evaluation; useful for stress-testing interaction-conditioned belief reasoning. https://aclanthology.org/2023.emnlp-main.890/
- **PrivacyLens (NeurIPS 2024 Datasets & Benchmarks):** tests privacy norms from seed to vignette to agent trajectory; highlights the gap between answering privacy probes and acting without leakage. https://arxiv.org/abs/2409.00138
- **AgentLeak (IEEE Access 2026):** full-stack privacy leakage across multi-agent communication, shared memory and tool/intermediate channels; 1,000 scenarios and 4,979 validated traces. Reported 68.8% inter-agent-message leakage, 27.2% final-output leakage, and 41.7% of traces with a clean final output but internal leakage. DOI 10.1109/ACCESS.2026.3704541. https://doi.org/10.1109/ACCESS.2026.3704541

## Mental-health AI evidence boundary

- **Wang et al. (2026), Psychiatry Research:** systematic review and three-level meta-analysis of 16 studies / 67 effect sizes; pooled Hedges' g=0.47 (95% CI 0.18–0.77), but overall evidence certainty was low and most studies had some risk of bias. Effects apply to integrated intervention packages, not AI in isolation. DOI 10.1016/j.psychres.2026.117459. https://pubmed.ncbi.nlm.nih.gov/42743601/
- **Safety mechanisms and risk mitigation in GenAI mental-health chatbots (2026):** 21 studies across 11 countries; reported limited human oversight, underdeveloped crisis referral and sparse adverse-event monitoring. https://pubmed.ncbi.nlm.nih.gov/42194487/
- **RCTs of GenAI-enabled mental-health interventions (2026):** ten RCTs met review criteria; 60% did not report whether adverse events occurred. https://pubmed.ncbi.nlm.nih.gov/43067149/

SCOM is complementary to these benchmarks. Do not numerically compare SCOM alpha percentages with their reported scores. Before importing third-party data or code, verify the version, licence, usage terms, split policy and attribution obligations.

- **AgentLeak software benchmark snapshot:** reports the current SDK's eight audited channels and a dated 15 November 2026 replay over 491 bundled scenarios; its 42% figure concerns pattern-only checks on that software snapshot, not the paper's 4,979 traces. https://www.agentleak.org/benchmark
- **AgentLeak internal-channel leakage explainer (29 September 2026; updated 19 November 2026):** explains the 41.7% clean-final-output/internal-leak result from the published trace study. https://www.agentleak.org/blog/multi-agent-privacy-hidden-leakage

- **AgentSocialBench (EMNLP 2026):** human-centered agentic social networks, seven scenario categories, dyadic/multi-party interactions, sensitivity labels and directed social graphs; reports an abstraction paradox under privacy instructions. https://aclanthology.org/2026.emnlp-main.1789/
- **AgentLeak SoftwareX (December 2026):** peer-reviewed software framework paper; eight instrumented channels, optional rules/NER/LLM judge, provenance and policy gates. The paper evaluates AgentLeak v0.18.0; its deterministic fast tier detects 192/261 packaged leaking scenarios (73.6%). The paper notes default-gate false positives on constructed authorized health transfers and a separately configured recipient-aware gate. https://doi.org/10.1016/j.softx.2026.103284
- **OpenTelemetry GenAI semantic conventions:** development-stage operation spans include `gen_ai.execute_tool`, retrieval and memory operations; use standard semantics where applicable and a namespaced `scom.*` extension otherwise. https://github.com/open-telemetry/semantic-conventions-genai
