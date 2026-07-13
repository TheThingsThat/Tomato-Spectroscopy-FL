# Literature Cited — Federated Interpretable Tomato-Disease Spectroscopy Project

IEEE-style references for all literature reviewed, considered, implemented, and tested across the project.
Role legend: **[Impl]** implemented · **[Test]** tested/reproduced · **[Rev]** reviewed (grounded design) ·
**[Cons]** considered/assessed (may have been dropped). All URLs verified via web search (2026-07).

## A. Spectral indices & feature engineering  (the 8/23 named-index bank; `features.py`, `bspline_features.py`)

[1] **[Rev]** J. W. Rouse, R. H. Haas, J. A. Schell, and D. W. Deering, "Monitoring vegetation systems in the Great Plains with ERTS," in *Proc. 3rd Earth Resources Technology Satellite-1 Symp. (NASA SP-351)*, Washington, DC, USA, 1974, pp. 309–317. https://ntrs.nasa.gov/citations/19740022614

[2] **[Rev]** J. A. Gamon, J. Peñuelas, and C. B. Field, "A narrow-waveband spectral index that tracks diurnal changes in photosynthetic efficiency," *Remote Sens. Environ.*, vol. 41, no. 1, pp. 35–44, 1992. https://doi.org/10.1016/0034-4257(92)90059-S

[3] **[Rev]** G. A. Carter, "Ratios of leaf reflectances in narrow wavebands as indicators of plant stress," *Int. J. Remote Sens.*, vol. 15, no. 3, pp. 697–703, 1994. https://doi.org/10.1080/01431169408954109

[4] **[Rev]** J. Peñuelas, I. Filella, C. Biel, L. Serrano, and R. Savé, "The reflectance at the 950–970 nm region as an indicator of plant water status," *Int. J. Remote Sens.*, vol. 14, no. 10, pp. 1887–1905, 1993. https://doi.org/10.1080/01431169308954010

[5] **[Rev]** A. A. Gitelson, Y. Gritz, and M. N. Merzlyak, "Relationships between leaf chlorophyll content and spectral reflectance and algorithms for non-destructive chlorophyll assessment in higher plant leaves," *J. Plant Physiol.*, vol. 160, no. 3, pp. 271–282, 2003. https://doi.org/10.1078/0176-1617-00887

[6] **[Rev]** M. N. Merzlyak, A. A. Gitelson, O. B. Chivkunova, and V. Y. Rakitin, "Non-destructive optical detection of pigment changes during leaf senescence and fruit ripening," *Physiol. Plant.*, vol. 106, no. 1, pp. 135–141, 1999. https://doi.org/10.1034/j.1399-3054.1999.106119.x

[7] **[Rev]** E. M. Barnes *et al.*, "Coincident detection of crop water stress, nitrogen status and canopy density using ground-based multispectral data," in *Proc. 5th Int. Conf. Precision Agriculture*, Bloomington, MN, USA, 2000. https://www.tucson.ars.ag.gov/unit/publications/PDFfiles/1356.pdf

[11] **[Impl][Test]** J. O. Ramsay and B. W. Silverman, *Functional Data Analysis*, 2nd ed. New York, NY, USA: Springer, 2005. https://doi.org/10.1007/b98888

## B. Plant-disease spectroscopy (motivation)

[8] **[Rev]** S. Sankaran, A. Mishra, R. Ehsani, and C. Davis, "A review of advanced techniques for detecting plant diseases," *Comput. Electron. Agric.*, vol. 72, no. 1, pp. 1–13, 2010. https://doi.org/10.1016/j.compag.2010.02.007

[9] **[Rev]** A.-K. Mahlein, "Plant disease detection by imaging sensors — parallels and specific demands for precision agriculture and plant phenotyping," *Plant Dis.*, vol. 100, no. 2, pp. 241–251, 2016. https://doi.org/10.1094/PDIS-03-15-0340-FE

[10] **[Rev]** A. Lowe, N. Harrison, and A. P. French, "Hyperspectral image analysis techniques for the detection and classification of the early onset of plant disease and stress," *Plant Methods*, vol. 13, art. no. 80, 2017. https://doi.org/10.1186/s13007-017-0233-z

## C. Federated learning (`federated_nn.py`, baselines)

[12] **[Impl][Test]** H. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. Agüera y Arcas, "Communication-efficient learning of deep networks from decentralized data," in *Proc. 20th Int. Conf. Artif. Intell. Statist. (AISTATS)*, PMLR vol. 54, 2017, pp. 1273–1282. https://proceedings.mlr.press/v54/mcmahan17a.html

[13] **[Impl][Test]** T. Li, A. K. Sahu, M. Zaheer, M. Sanjabi, A. Talwalkar, and V. Smith, "Federated optimization in heterogeneous networks," in *Proc. 3rd Conf. Mach. Learn. Syst. (MLSys)*, 2020, pp. 429–450. https://arxiv.org/abs/1812.06127

[14] **[Impl][Test]** S. J. Reddi *et al.*, "Adaptive federated optimization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021. https://arxiv.org/abs/2003.00295

[15] **[Cons]** S. P. Karimireddy, S. Kale, M. Mohri, S. J. Reddi, S. U. Stich, and A. T. Suresh, "SCAFFOLD: Stochastic controlled averaging for federated learning," in *Proc. 37th Int. Conf. Mach. Learn. (ICML)*, PMLR vol. 119, 2020, pp. 5132–5143. https://proceedings.mlr.press/v119/karimireddy20a.html

[16] **[Rev]** P. Kairouz, H. B. McMahan, B. Avent, A. Bellet, M. Bennis, A. N. Bhagoji, *et al.*, "Advances and open problems in federated learning," *Found. Trends Mach. Learn.*, vol. 14, no. 1–2, pp. 1–210, 2021. https://doi.org/10.1561/2200000083

[17] **[Impl]** J. Wu, S. Chen, Y. Yang, Y. Li, S. Hou, R. Jing, Z. Wang, W. Chen, and Z. Tian, "FedDTPT: Federated discrete and transferable prompt tuning for black-box large language models," *arXiv:2411.00985*, 2024. https://arxiv.org/abs/2411.00985

## D. LLM prompting, agents & retrieval (aggregators, client prompting, SDAAP)

[18] **[Test]** T. B. Brown *et al.*, "Language models are few-shot learners," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020. https://arxiv.org/abs/2005.14165

[19] **[Impl][Test]** J. Wei, X. Wang, D. Schuurmans, M. Bosma, B. Ichter, F. Xia, E. H. Chi, Q. V. Le, and D. Zhou, "Chain-of-thought prompting elicits reasoning in large language models," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 35, 2022, pp. 24824–24837. https://arxiv.org/abs/2201.11903

[20] **[Impl][Test]** Z. Zhang, A. Zhang, M. Li, and A. Smola, "Automatic chain of thought prompting in large language models," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2023. https://arxiv.org/abs/2210.03493

[21] **[Impl]** P. Lewis *et al.*, "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020. https://arxiv.org/abs/2005.11401

[22] **[Impl]** J. Wang, J. Wang, B. Athiwaratkun, C. Zhang, and J. Zou, "Mixture-of-agents enhances large language model capabilities," *arXiv:2406.04692*, 2024. https://arxiv.org/abs/2406.04692

[23] **[Cons]** A. Madaan *et al.*, "Self-refine: Iterative refinement with self-feedback," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 36, 2023, pp. 46534–46594. https://arxiv.org/abs/2303.17651

[24] **[Impl]** C. Yang, X. Wang, Y. Lu, H. Liu, Q. V. Le, D. Zhou, and X. Chen, "Large language models as optimizers," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024. https://arxiv.org/abs/2309.03409

[25] **[Impl][Test]** A. Zhao, D. Huang, Q. Xu, M. Lin, Y.-J. Liu, and G. Huang, "ExpeL: LLM agents are experiential learners," in *Proc. AAAI Conf. Artif. Intell.*, vol. 38, no. 17, 2024, pp. 19632–19642. https://arxiv.org/abs/2308.10144

[26] **[Impl][Test]** S. Ouyang, J. Yan, I.-H. Hsu, Y. Chen, K. Jiang, Z. Wang, *et al.*, "ReasoningBank: Scaling agent self-evolving with reasoning memory," *arXiv:2509.25140*, 2025. https://arxiv.org/abs/2509.25140

## E. Dataset shift & conformal prediction (`conformal.py`, the concept-shift framing)

[27] **[Rev]** J. Quiñonero-Candela, M. Sugiyama, A. Schwaighofer, and N. D. Lawrence, Eds., *Dataset Shift in Machine Learning*. Cambridge, MA, USA: MIT Press, 2009. https://doi.org/10.7551/mitpress/9780262170055.001.0001

[28] **[Rev]** J. G. Moreno-Torres, T. Raeder, R. Alaiz-Rodríguez, N. V. Chawla, and F. Herrera, "A unifying view on dataset shift in classification," *Pattern Recognit.*, vol. 45, no. 1, pp. 521–530, 2012. https://doi.org/10.1016/j.patcog.2011.06.019

[29] **[Rev]** V. Vovk, A. Gammerman, and G. Shafer, *Algorithmic Learning in a Random World*. New York, NY, USA: Springer, 2005. https://doi.org/10.1007/b106715

[30] **[Impl][Test]** A. N. Angelopoulos and S. Bates, "Conformal prediction: A gentle introduction," *Found. Trends Mach. Learn.*, vol. 16, no. 4, pp. 494–591, 2023. https://arxiv.org/abs/2107.07511

## F. Spectroscopy-LLM systems

[31] **[Impl]** J. Liang, Z. Xie, Z. Yu, and X. Yu, "Enhancing spectral knowledge interrogation: A reliable retrieval-augmented generative framework on large language models" (SDAAP dataset + QA system), *arXiv:2408.11557*, 2024. https://arxiv.org/abs/2408.11557

[32] **[Cons]** Z. Xie, Z. Chen, J. Liang, X. Yu, and Z. Yu, "LUMIR: An LLM-driven unified agent framework for multi-task infrared spectroscopy reasoning," *arXiv:2507.21471*, 2025. https://arxiv.org/abs/2507.21471

[33] **[Cons]** Y. Su, J. Chen, Z. Jiang, Z. Zhong, L. Wang, Q. Liu, and Z. Zhang, "SpectraLLM: Uncovering the ability of LLMs for molecular structure elucidation from multi-spectral data," *arXiv:2508.08441*, 2025 (accepted, ICLR 2026). https://arxiv.org/abs/2508.08441

## G. Prior lab work (internal — complete before submission)

[34] **[Test]** J. Zhou *et al.*, "[Prior lab study: federated (B-spline + NN/FedProx) classification of the tomato VIS/NIR seedling-disease dataset]," 2025. **[verify — complete title, authors, and venue with the lab's actual publication.]**

[35] **[Test]** A. Debnath, "[Federated learning course project (ESI6617): B-spline functional representation + FedAvg/FedProx/SCAFFOLD on the same tomato dataset]," 2025, unpublished. **[internal reference; not a public citation.]**
