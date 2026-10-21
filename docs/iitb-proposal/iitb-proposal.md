---
title: 'Portable Single-Lead ECG with FPGA Edge Intelligence for Connected Rhythm Assessment in Tribal Healthcare'
subtitle: 'TIH–IoT, IIT Bombay | Technology Development Program 2026 — Call 10'
author: '[Principal Investigator name] · [Institution / DPIIT-recognized startup]'
date: 'Draft prepared 19 October 2026'
fontsize: 11pt
papersize: a4
geometry: margin=25mm
colorlinks: true
---

**Theme:** Healthcare and MedTech; Internet of Things  
**Project duration:** 12 months from sanction  
**Funding requested:** INR 24,78,000, including provision for GST  
**Status:** Working proposal for applicant review. Bracketed fields require completion. Quantitative specifications below are proposed acceptance targets, not demonstrated results.

# Cover Sheet

| Field | Details |
|:--|:--|
| Project title | Portable Single-Lead ECG with FPGA Edge Intelligence for Connected Rhythm Assessment in Tribal Healthcare |
| Principal Investigator / Project Leader | [Name, designation, affiliation, postal address, phone, email] |
| Co-Principal Investigator | [Name, designation, affiliation, address, phone, email; or not applicable] |
| Clinical collaborator | [Named clinician and institution; role, contact details and letter of commitment] |
| Community / implementation collaborator | [Tribal health service / PHC / NGO; named contact and deployment location] |
| Applicant eligibility | [Recognized Indian institution and recognition certificate, or DPIIT-recognized startup and registration] |
| Scheduled Tribe eligibility / benefit route | [PI/PL ST documentary evidence, where applicable; otherwise substantial ST-beneficiary case and evidence plan] |
| Entry readiness | TRL 4 evidence required before submission; current repository evidence is insufficient to establish this level |
| Intended exit readiness | Target TRL 6: integrated prototype demonstrated in a relevant, supervised healthcare environment, conditional on approvals |
| Submission date | [Actual submission date; call deadline displayed as 20 October 2026] |

# Executive Summary

This project proposes a portable, battery-operated single-lead electrocardiogram (ECG) system that combines FPGA-based rhythm analysis with an offline-capable IoT application for supervised use in tribal healthcare settings. The intended workflow enables a trained health worker to acquire an ECG, inspect signal quality, obtain scores for supported rhythm findings locally, and share selected recordings with an authorized clinician when connectivity is available.

Existing project assets include a Lead-II neural-network specification and patient-separated training experiments. The funded work will integrate acquisition electronics, integer inference, secure communication and a clinician review interface into an engineering prototype. Entry at TRL 4 will be claimed only with supporting laboratory validation evidence.

Over 12 months, the project will produce five integrated prototypes, a reproducible model and FPGA verification package, an offline-first application, and a supervised feasibility report targeting 100 adult participants, including at least 80 documented Scheduled Tribe beneficiaries. Clinical and community partners, ethics approval and recruitment feasibility must be confirmed before enrolment.

Engineering targets include 250 Hz acquisition, ten-second analysis windows refreshed once per second, inference within one second, at least eight hours of battery operation and a five-unit-build bill of materials below INR 15,000 per unit. Model targets and pilot outcomes will be reported separately, including uncertainty and failures.

The requested INR 24.78 lakh supports engineering, prototypes, validation and partner-supported field work. The intended outcome is a demonstrable connected rhythm-assessment platform and a documented path toward product development; independent diagnosis and unsupervised deployment are outside this project’s scope.

# Background

## History

The originating FPGA ECG project seeks to detect and classify selected rhythm abnormalities using fewer ECG leads and a computing platform smaller than a ZedBoard-class development system. Its current technical direction uses ten-second Lead-II recordings, a compact one-dimensional convolutional neural network, and separate outputs for individual findings and the presence of any finding in a defined target set.

Available materials specify deterministic preprocessing, patient-separated PTB-XL training, quantization and a rolling-window FPGA interface. Training scripts, logs and checkpoints exist; their presence does not establish clinical effectiveness or integrated hardware readiness. The inspected RTL folders do not establish a completed inference implementation.

This proposal extends that engineering direction into an application-oriented IoT prototype with a defined tribal healthcare use case. It shifts the emphasis from model development alone to acquisition quality, dependable local inference, delayed synchronization, clinician review and measurable deployment feasibility. Evidence of a laboratory-validated integrated subsystem must accompany a TRL 4 entry claim. Without that evidence, the project is not ready for this call’s stated entry requirement.

## Statement of the problem

**Use case and intended users.** A trained health worker at a participating tribal health facility or outreach session records a short ECG from a consenting adult. The device checks acquisition integrity and displays the trace alongside supported rhythm scores. The health worker may repeat a poor-quality recording and upload an encrypted record for clinician review when a connection becomes available. Clinical decisions remain with qualified staff under the partner’s existing care pathway. This use case is a proposal hypothesis: the partner must confirm it through documented stakeholder discussions before submission, with workflow refinement in Month 1.

**Problem addressed.** The engineering challenge is to provide reproducible ECG capture and local analysis where continuous network access cannot be assumed, while retaining a useful trace and audit trail for remote review. The project will test whether this workflow is acceptable and practical at the selected sites. It does not assume a measured disease prevalence, a quantified service gap or an established partnership in an unnamed community.

**Existing work and differentiation.** PTB-XL provides annotated ECG recordings and recommended patient-respecting evaluation folds [2]. Single-lead ECG interpretation is already an established product category; the FDA’s published review of an ECG software application illustrates that such functionality is not new to the world [3]. The proposed contribution is the integration of a compact, numerically verified FPGA model with explicit signal-quality handling and disconnected operation for a partner-defined workflow. FPGA inference is a design choice to be benchmarked against an MCU implementation, rather than an assumed power or cost advantage.

**Scientific and technical approach.** A biopotential front end acquires a Lead-II-like differential signal using right-arm and left-leg measurement contacts and a reference/bias electrode as appropriate to the front-end design. Single lead refers to one measured ECG channel, not necessarily two physical contacts. The analogue chain, filtering and ADC must preserve the waveform required by the model. A verified conversion produces 2,500 samples at 250 Hz per ten-second window. Window centering, training-derived scaling and clipping must match the software reference.

The proposed five-stage 1D-CNN uses 16, 24, 32, 48 and 64 channels, global temporal averaging and a 32-unit shared dense representation. A multilabel head produces supported finding scores; a separate binary head predicts any member of the frozen target set. Initial research labels are AFIB, AFLT, SVTAC, PSVT, SVARR, BIGU, TRIGU, STACH, SBRAD, SARRH, PAC and PVC. The clinical collaborator must approve the final supported vocabulary and interpretation of sinus findings. A negative output means no supported target was predicted; it does not establish a normal ECG or exclude other disease.

Batch-normalization folding and an initial INT8-weight/activation, INT32-accumulation implementation will be evaluated against floating point. The FPGA preserves continuous acquisition while taking coherent snapshots once per second after ten seconds of initial history. Results include timestamps, model version and integrity flags. The phone or gateway manages identity, encrypted storage, authenticated synchronization and clinician review. Inference continues during network outages.

**Novelty and intellectual property.** No first-in-world or freedom-to-operate claim is made. A documented patent and prior-art search covering portable ECG, edge inference, acquisition interfaces and synchronization will precede any patent claim. Existing code, datasets, third-party licences and pre-existing IP will be inventoried separately from grant-generated work. The applicant will disclose project-generated IP to TIH–IoT and implement the call’s joint-ownership requirement through the grant agreement [1].

## Objectives

Within 12 months, develop five portable single-lead ECG prototypes integrating 250 Hz acquisition, ten-second rolling analysis and offline-capable synchronization. Target inference below one second, eight-hour battery operation, device mass below 250 g and a prototype BOM below INR 15,000. Establish integer/FPGA numerical parity and quantify predictive performance on unseen patients. Demonstrate the workflow with 100 consenting adults, targeting at least 80 documented ST beneficiaries, subject to ethics approval. Measure usability, recording quality and clinician agreement. Confirm TRL 4 entry evidence and target a supervised relevant-environment demonstration at exit.

## Deliverables

Five integrated prototypes; schematics, BOM and assembly files; versioned firmware, FPGA build and integer reference; frozen model and patient-separated evaluation report; offline application and authenticated clinician review interface; laboratory latency, power, battery and signal-integrity measurements; supervised feasibility dataset and report targeting 100 adults and at least 80 documented ST beneficiaries; training materials for ten health workers; documented partner feedback, risk register, manufacturing estimate and commercialization plan. Acceptance requires disclosed failures and confidence intervals, not headline accuracy alone. All human-use deliverables depend on approved protocols and signed partner commitments.

## Project Plan with Major Milestones

The 12-month schedule starts at T0, the sanctioned project start date. Existing computing resources and eligible institutional support are assumed; their availability must be confirmed. The timeline reserves the final quarter for supervised deployment and closure rather than starting clinical recruitment before the engineering system is ready.

| Month | Milestone and review evidence |
|:--|:--|
| 1 | Confirm clinical/community partners and stakeholder use case; freeze intended use, target vocabulary, recruitment plan and requirements. Record entry-TRL evidence, pre-existing IP and ethics submission. |
| 2 | Freeze patient-separated data manifests and preprocessing; select candidate FPGA/front end using resource estimates; obtain component quotations and MCU baseline plan. |
| 3 | Complete reproducible FP32 baseline and quantized validation report. Freeze model selection rule, thresholds and integer arithmetic contract. |
| 4 | Complete acquisition board revision and bench replay; test clipping, missing samples, contact loss, timestamps and resampling parity. |
| 5 | Implement FPGA datapath and continuous-window controller; demonstrate bit-exact agreement with the integer reference and acquisition under backpressure. |
| 6 | Integrate first complete unit and offline application; review latency, power and preliminary safety verification. Midpoint gate: working end-to-end bench demonstration. |
| 7 | Assemble five units; complete engineering verification, battery tests and authenticated synchronization with disconnection/retry testing. |
| 8 | Complete clinician dry runs, usability refinement and staff training. Obtain required ethics, institutional and site permissions before participant use. |
| 9 | Begin approved supervised feasibility recruitment; review first 20 participants for recording quality and workflow failures. No model tuning on the pilot evaluation set. |
| 10 | Continue recruitment and independent clinical annotation; audit beneficiary evidence, synchronization reliability and device faults. |
| 11 | Target completion of 100 participants; freeze study dataset and analyse feasibility, subgroup results and diagnostic agreement where supported. |
| 12 | Deliver prototype demonstration, technical/financial reports, utilization documentation, beneficiary evidence, manufacturing plan and technology-transfer package. |

**Engineering acceptance targets.** Targets are proposed specifications to be verified, not current performance claims.

| Parameter | Proposed acceptance and measurement |
|:--|:--|
| Acquisition | One channel at 250 Hz after verified conversion; compare timebase and amplitude to a calibrated ECG simulator across the specified input range. Freeze bandwidth, ADC range and noise limits in Month 1. |
| Rolling inference | First valid result after ten seconds; thereafter one update per second, each completed within one second of snapshot completion; no dropped samples in an eight-hour bench stream. |
| Numerical correctness | Bit-exact integer-reference/FPGA logits on a versioned replay corpus and directed overflow, reset and saturation cases. |
| Quantization | Target no more than 0.02 absolute loss in binary AUROC and macro AP on validation; revise precision if necessary before freezing. |
| Predictive evaluation | Proposed binary development gate: sensitivity at least 0.80 and specificity at least 0.80 at a validation-frozen threshold. Report held-out results and confidence intervals even if the gate is missed. |
| Portability | Mass below 250 g excluding phone and disposable electrodes; at least eight hours per charge under a declared capture/inference/synchronization duty cycle. |
| Cost | Five-unit-build BOM below INR 15,000 per device excluding phone, tooling, labour, certification and nonrecurring development. Verify using dated quotations. |
| Connected operation | Retain at least 100 ten-second sessions offline; recover all queued records without duplicate clinical entries after a 24-hour connectivity interruption. |
| Supervised feasibility | Target 100 adults, including at least 80 ST beneficiaries; at least 90% obtain an interpretable recording within two attempts, and median operator time below five minutes. |

**Model evaluation.** Use PTB-XL folds 1–8 for training, fold 9 for validation and fold 10 for final evaluation, with patient-overlap assertions [2]. Save model, vocabulary, preprocessing and split hashes. Select one model and freeze thresholds using validation alone. If fold 10 has already informed previous choices, disclose that use and obtain an independent untouched evaluation set. Report binary sensitivity, specificity, AUROC, AP, F1 and confusion matrix; report per-label support, sensitivity, precision and AP. Bootstrap confidence intervals at patient level. An unmet accuracy target triggers a documented limitation and scope review, not repeated selection on the test set.

**Supervised feasibility design.** The proposed study recruits consenting adults at [site and district] through [partner]. Obtain institutional ethics approval, site permissions and a qualified clinical lead before enrolment. Recruitment is consecutive within the approved workflow where feasible; do not recruit only readily classifiable recordings. A clinician blinded to model scores reviews an independent reference ECG or another protocol-approved reference assessment obtained in the same visit. Specify adjudication, exclusions, paired-record timing and handling of uncertain findings before recruitment. Report all attempted sessions, repeat recordings, contact failures and indeterminate outputs.

The 100-participant target evaluates workflow feasibility; it is not a powered confirmatory diagnostic study and may contain too few positive examples for individual arrhythmias. Report participant-level confidence intervals, positive-case counts and exploratory agreement without claiming disease-wide validation. No autonomous diagnosis or model-directed treatment is proposed. Staff follow the clinical partner’s usual escalation procedure regardless of model output.

**Substantial ST benefit.** Confirm at least one named partner serving an ST community and a site-specific beneficiary plan before submission. Target 80 ST participants among 100 total participants and ten trained health workers at the participating services. Measure recording success, time per session, completed clinician reviews, referral completion where consented and feasible, and partner willingness to continue use. Collect documentary evidence of ST beneficiary status as required by the call through a consented, access-restricted process approved by the institution. Keep identity/status evidence separate from research waveforms; submit only the minimum evidence accepted by TIH–IoT. Community participation and documentary verification must be confirmed with the partner rather than asserted from geography alone.

**Safety and data handling.** Before participant connection, obtain competent review of the front end, battery/charging arrangement, leakage-current protection, electrode interface and relevant electrical-safety requirements. Define applicable medical-device and software requirements with the institution’s regulatory adviser. Prototype testing does not establish certification. Encrypt stored records and transfers; use role-based clinician access, audit logging and a documented retention/deletion schedule. Log device/model versions and explicitly flag poor-quality histories. The protocol specifies consent language, clinical responsibilities, incident reporting and lawful data processing.

**Principal risks and responses.**

| Risk | Response and decision point |
|:--|:--|
| Entry TRL or eligibility cannot be supported | Resolve before submission. Training checkpoints alone cannot support a laboratory-integrated TRL 4 claim. |
| Single-lead performance is inadequate | Narrow claims to supported findings; analyse errors and acquisition geometry; do not substitute a larger model without repeating frozen evaluation. |
| FPGA exceeds power, resource or BOM target | Compare MCU and FPGA measurements by Month 6; reduce parallelism or precision where validated, and report the resulting product trade-off. |
| Ethics/partner approvals or recruitment are delayed | Start approvals in Month 1. Continue bench verification; seek an approved schedule amendment rather than replacing participant evidence with simulator data. |
| Motion, poor electrode contact or domain shift | Require quality checks and repeat capture; retain invalid outcomes in feasibility denominators and assess acquired signals separately from PTB-XL. |
| Few positive rhythm cases | Report wide intervals and feasibility outcomes; plan a later powered study without overstating pilot diagnostic performance. |

## Resources and budget

**People and facilities.** Proposed team: PI for oversight, an embedded/FPGA engineer for 12 months, an ML/software engineer for 12 months, clinical supervision and part-time field coordination. Existing institutional computers and laboratory access are assumed. Obtain written confirmation of bench instruments, compute access, procurement support and clinician time. No collaborator funding transfer is assumed; if a funded partner is added, provide a separate institutional budget and reconcile the combined total.

The following estimate follows the official template’s budget categories. All figures are INR; equipment is exclusive of GST. Institutional finance must confirm tax treatment and eligible charges. The estimate includes an 18% GST provision on the template’s total project value to keep the maximum modeled request below INR 25 lakh; this is a budgeting assumption, not a tax determination. No faculty fee is requested.

| Sr. | Item and basis | T0 allocation | T0 + 6 months | Total |
|--:|:--|--:|--:|--:|
| 1 | Manpower: FPGA engineer 12 × 45,000; ML/software engineer 12 × 40,000; field/clinical coordination 6 × 30,000 | 5,10,000 | 6,90,000 | 12,00,000 |
| 2 | Equipment: FPGA development/debug hardware 1,20,000; ECG simulator/test access 80,000; measurement accessories 50,000 | 2,00,000 | 50,000 | 2,50,000 |
| 3 | Consumables: prototype PCBs/front ends, electrodes, batteries, enclosures and assembly rework | 1,00,000 | 1,00,000 | 2,00,000 |
| 4 | Travel: partner visits, supervised field sessions and training | 30,000 | 70,000 | 1,00,000 |
| 5 | Miscellaneous: specialist review/testing, documentation and modest application hosting | 30,000 | 50,000 | 80,000 |
| 6 | Contingency | 35,000 | 35,000 | 70,000 |
| 7 | Subtotal (1–6) | 9,05,000 | 9,95,000 | 19,00,000 |
| 8 | Institutional overhead | 95,000 | 1,05,000 | 2,00,000 |
| 9 | Faculty fee | 0 | 0 | 0 |
| 10 | Total project value (7+8+9) | 10,00,000 | 11,00,000 | 21,00,000 |
| 11 | GST provision: 18% of row 10 | 1,80,000 | 1,98,000 | 3,78,000 |
| 12 | Grand total (10+11) | 11,80,000 | 12,98,000 | **24,78,000** |

Contingency is 3.33% of the pre-GST project value. Overhead is 10.53% of the subtotal and 9.52% of the pre-GST value, within both ceilings stated in the template’s table and footnote. Remaining headroom to INR 25 lakh is INR 22,000. Equipment and consumable estimates require supplier quotations. The INR 15,000 unit BOM target excludes development boards, simulator access and nonrecurring engineering; all five final units must be costed separately from those development purchases.

**Proposed tranche schedule.** Allocation columns above indicate planned spending periods; releases below include a final holdback and therefore differ from those allocations. Institutional bridging of the holdback must be confirmed. Actual releases remain subject to TIH–IoT’s agreement.

| Release | Amount including modeled GST | Release evidence / funded stage |
|:--|--:|:--|
| T0 | 11,80,000 | Sanction and agreement; entry evidence; staff/procurement and Months 1–6 work |
| T0 + 6 months | 10,50,200 | Midpoint integrated demonstration and financial/progress review; Months 7–12 execution |
| T0 + 12 months | 2,47,800 | Proposed 10% final holdback against final deliverables, closure report and UC/SE; template explicitly requires this for startup/industry |
| Total | **24,78,000** | 12-month project |

## Category of New Technology/Product

**Primary category: Cost Reductions. Secondary category: Improvements and Revisions to existing Products.** These are intended outcomes to be tested through benchmark and cost evidence. The proposal integrates existing acquisition and inference principles into a locally engineered, offline-capable connected system. Commercial differentiation will depend on demonstrated total operating cost, reliable recording, clinician usability and maintainability. No new-to-the-world classification is claimed.

**Commercialization pathway.** Initial users are intended to be partner health facilities, outreach providers and telemedicine services. During Months 8–12, obtain structured feedback from at least three potential institutional adopters; document willingness to pay, consumable costs, maintenance responsibility, connectivity needs and procurement constraints. Compare the FPGA prototype against an MCU baseline using the same model, input and workload. Produce a component-sourcing and assembly plan, a draft servicing model and an evidence-based estimate for a 100-unit build. Do not infer a retail price from BOM alone. Subsequent commercialization requires an appropriately powered clinical evaluation, applicable regulatory work, manufacturing controls and partner agreements; these are later-stage activities beyond this grant’s prototype demonstration.

# Appendix

## Supporting Documentation

**Evidence available in this project.** `README.md` defines the reduced-lead FPGA arrhythmia objective. `docs/single-lead-arrythmia-model/single_lead_arrhythmia_model.tex` specifies the rolling Lead-II model, training and verification contract. `training/lead-ii-training/trial-3/README.md` and its run directory contain training procedures and experiment artifacts. These establish an engineering starting point, not approved clinical performance. The ICMR proposal source contains only an incomplete title and provides no substantive proposal text to reuse.

**Documents to complete before submission.**

- Replace all bracketed applicant, site and partner fields; obtain eligible institution/startup registration evidence and the prescribed institutional endorsement where applicable.
- Resolve and document the call’s ST eligibility/beneficiary route, including named partners, recruitment access and an acceptable beneficiary-documentation method.
- Attach a dated TRL 4 evidence dossier: laboratory setup, subsystem integration, repeatable measurements, photographs, results and investigator sign-off. Do not claim this level from a future work plan.
- Confirm stakeholder discussions and obtain clinical/community letters specifying staff, sites, responsibilities and access to reference assessment.
- Obtain budget quotations and finance approval of GST, overheads, salary rates and any collaborator split; reconcile all totals across submission files.
- Fill the prescribed presentation and milestone/budget workbook. This proposal’s tables provide source content but do not replace those separately required formats.
- Complete the official Word-format proposal and upload its PDF through the application portal. The companion editable file follows the template’s section structure; transfer into the exact downloaded template if its visual formatting is required by the portal.
- Prepare the ethics/protocol package, consent and data management plan; record approval status accurately. An optional two-minute use-case video may accompany the application.

**Source references.**

[1] TIH–IoT, IIT Bombay. *TDP 10 — Call for Proposal 2026*, including linked Project Proposal Format. Accessed 19 October 2026. <https://tihiitb.org/programs/technology-product-development/cfp-2026-10/>. Official template: <https://docs.google.com/document/d/18_yKUjRm6Ldg6_LYRnB2ERTFKDLmjVKA/edit>.

[2] Wagner P, Strodthoff N, Bousseljot R-D, Samek W, Schaeffter T. *PTB-XL, a large publicly available electrocardiography dataset*, version 1.0.3. PhysioNet, 2022. <https://physionet.org/content/ptb-xl/1.0.3/>. Supports the dataset and patient-respecting evaluation design; it is not evidence of performance in the proposed community.

[3] US Food and Drug Administration. *De Novo Classification Request for ECG App*, DEN180044, decision summary. <https://www.accessdata.fda.gov/cdrh_docs/reviews/DEN180044.pdf>. Cited as prior product-category evidence; no equivalence or clearance is implied for this prototype.
