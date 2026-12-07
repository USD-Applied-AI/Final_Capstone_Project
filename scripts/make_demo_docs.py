"""Generate SYNTHETIC demo documents (fictional trial) covering every pipeline path.

    python scripts/make_demo_docs.py            -> data/samples/

All content is fictional (drug "ZX-101", sponsor "Example Therapeutics"); identifiers are made up.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_eval_set import write_docx, write_pdf, write_pptx, write_txt  # noqa: E402
from clinready.eval.degrade import inject_phi, ocr_noise, truncate  # noqa: E402

PROTOCOL = """CLINICAL STUDY PROTOCOL

A Phase 2, Randomized, Double-Blind, Placebo-Controlled Study to Evaluate the Efficacy and Safety of ZX-101 in Adults with Moderate to Severe Plaque Psoriasis

Protocol Number: EXT-ZX101-201
ClinicalTrials.gov Identifier: NCT09990001
Sponsor: Example Therapeutics Inc. (synthetic demonstration sponsor)
Protocol Version: 3.0
Date: 15 March 2024

1 PROTOCOL SUMMARY

1.1 Synopsis
This is a Phase 2, multicenter, randomized, double-blind, placebo-controlled, parallel-group study in adults with moderate to severe plaque psoriasis. Approximately 240 participants will be randomized in a 1:1:1 ratio to receive ZX-101 100 mg, ZX-101 200 mg, or placebo administered orally once daily for 16 weeks. The primary endpoint is the proportion of participants achieving at least a 75% improvement from baseline in the Psoriasis Area and Severity Index (PASI 75) at Week 16.

2 INTRODUCTION

2.1 Background
Plaque psoriasis is a chronic, immune-mediated inflammatory skin disease affecting approximately 2% to 3% of the adult population. Despite the availability of biologic therapies, many patients prefer an oral treatment option with a favourable safety profile. ZX-101 is an investigational, orally administered, selective tyrosine kinase 2 inhibitor that modulates interleukin-23 and type I interferon signalling.

2.2 Study Rationale
Nonclinical studies demonstrated dose-dependent inhibition of interleukin-23 signalling by ZX-101. In a Phase 1 study in healthy volunteers, single and multiple doses of ZX-101 up to 400 mg were well tolerated. This Phase 2 study will establish the efficacy and safety of two dose levels to support dose selection for Phase 3.

3 OBJECTIVES AND ENDPOINTS

3.1 Primary Objective and Endpoint
The primary objective is to evaluate the efficacy of ZX-101 compared with placebo. The primary endpoint is the proportion of participants achieving PASI 75 at Week 16.

3.2 Secondary Objectives and Endpoints
Secondary endpoints include the proportion of participants achieving a static Physician Global Assessment (sPGA) score of 0 or 1 at Week 16, the proportion achieving PASI 90 at Week 16, the change from baseline in the Dermatology Life Quality Index (DLQI) at Week 16, and the incidence of treatment-emergent adverse events through Week 20.

4 STUDY DESIGN

4.1 Overall Design
This is a randomized, double-blind, placebo-controlled, parallel-group study conducted at approximately 40 sites in North America and Europe. The study consists of a screening period of up to 4 weeks, a 16-week double-blind treatment period, and a 4-week safety follow-up period. Randomization will be stratified by body weight (less than 90 kg versus 90 kg or more) and prior biologic exposure.

4.2 Justification for Dose
The 100 mg and 200 mg once-daily doses were selected based on Phase 1 pharmacokinetic and pharmacodynamic data showing greater than 80% target inhibition at trough for both doses.

5 STUDY POPULATION

5.1 Inclusion Criteria
Participants are eligible to be included in the study only if all of the following criteria apply: age 18 to 75 years inclusive at screening; diagnosis of chronic plaque psoriasis for at least 6 months; PASI score of 12 or greater, sPGA score of 3 or greater, and body surface area involvement of 10% or greater at screening and baseline; candidate for systemic therapy or phototherapy.

5.2 Exclusion Criteria
Participants are excluded from the study if any of the following criteria apply: non-plaque forms of psoriasis; history of serious or recurrent infection; active or latent tuberculosis; use of a biologic therapy within 12 weeks before baseline; pregnancy or breastfeeding; estimated glomerular filtration rate below 45 mL/min/1.73 m2.

6 STUDY INTERVENTION

6.1 Study Intervention Administered
ZX-101 will be supplied as 50 mg film-coated tablets. Participants will take four tablets orally once daily in the morning with water. Matching placebo tablets will be provided to maintain the blind. Dose modifications are not permitted.

6.2 Treatment Compliance
Compliance will be assessed by tablet counts at each visit. Participants who take less than 80% of the prescribed doses between two visits will receive additional counselling.

7 STUDY ASSESSMENTS AND PROCEDURES

7.1 Schedule of Activities
Study visits will occur at screening, baseline (Day 1), and Weeks 2, 4, 8, 12, 16, and 20. PASI, sPGA, and body surface area will be assessed at every visit from baseline. The DLQI will be completed at baseline, Week 8, and Week 16. Safety laboratory tests will be collected at screening, baseline, and Weeks 4, 8, 16, and 20.

7.2 Efficacy Assessments
The PASI combines the extent of body surface involvement in four anatomical regions with the severity of desquamation, erythema, and plaque induration. Assessments will be performed by trained, blinded investigators.

8 SAFETY AND ADVERSE EVENTS

8.1 Definition of Adverse Events
An adverse event is any untoward medical occurrence in a clinical study participant, temporally associated with the use of study intervention, whether or not considered related to the study intervention.

8.2 Reporting of Serious Adverse Events
All serious adverse events must be reported to the sponsor within 24 hours of the investigator becoming aware of the event. Adverse events of special interest include serious infections, herpes zoster, and malignancies.

9 STATISTICAL CONSIDERATIONS

9.1 Sample Size Determination
A sample size of 80 participants per group provides more than 90% power to detect a difference of 35 percentage points in PASI 75 response between each ZX-101 dose and placebo, assuming a placebo response rate of 10%, at a two-sided significance level of 0.025 for each comparison.

9.2 Analysis Populations
The full analysis set includes all randomized participants who receive at least one dose of study intervention. The safety analysis set includes all participants who receive at least one dose.

9.3 Statistical Analyses
The primary endpoint will be analysed using a Cochran-Mantel-Haenszel test stratified by randomization factors. Participants with missing Week 16 data will be considered non-responders. Multiplicity will be controlled using a fixed-sequence testing procedure.

10 ETHICS AND INFORMED CONSENT

10.1 Regulatory and Ethical Considerations
This study will be conducted in accordance with the Declaration of Helsinki, ICH Good Clinical Practice guidelines, and applicable regulatory requirements. The protocol and informed consent form must be approved by an Institutional Review Board or Independent Ethics Committee before the study begins.

10.2 Informed Consent Process
The investigator will explain the nature of the study to each participant and obtain written informed consent before any study-specific procedure is performed.

11 DATA HANDLING AND RECORD KEEPING

11.1 Data Management
Data will be recorded in an electronic case report form. Source documents will be retained at the site for at least 15 years after study completion. The sponsor will perform risk-based monitoring.

12 REFERENCES

1. Example Author A, Example Author B. Epidemiology of psoriasis. Synthetic Journal of Dermatology. 2020;1:1-10.
2. Example Author C. Tyrosine kinase 2 inhibition in immune-mediated disease. Synthetic Reviews. 2021;2:11-20.
"""

ICF = """INFORMED CONSENT FORM

Study Title: A Phase 2 Study of ZX-101 in Adults with Plaque Psoriasis
Protocol Number: EXT-ZX101-201   ClinicalTrials.gov Identifier: NCT09990001
Sponsor: Example Therapeutics Inc. (synthetic demonstration sponsor)
Version 2.0, 1 April 2024

WHAT IS THE PURPOSE OF THIS STUDY?
You are being asked to take part in a research study because you have plaque psoriasis. The purpose of this study is to find out whether an experimental medicine called ZX-101 helps clear psoriasis and whether it is safe. About 240 people will take part.

WHAT WILL HAPPEN DURING THE STUDY?
If you agree to take part, you will visit the study clinic about 9 times over 24 weeks. You will take tablets by mouth once a day for 16 weeks. You will have a 2 in 3 chance of receiving ZX-101 and a 1 in 3 chance of receiving placebo, a tablet with no medicine in it. At study visits, the study doctor will examine your skin, and you will give blood samples.

WHAT ARE THE RISKS AND DISCOMFORTS?
ZX-101 may cause side effects. The most common side effects seen so far were headache, nausea, and common colds. ZX-101 may lower your ability to fight infections. Blood draws may cause bruising or discomfort.

ARE THERE ANY BENEFITS?
Your psoriasis may improve, but this is not guaranteed. What we learn may help other people with psoriasis in the future.

WHAT ARE THE ALTERNATIVES?
You do not have to join this study to get treatment. Other treatments for psoriasis include creams, light therapy, and approved tablets or injections. Your doctor can explain these to you.

HOW WILL MY INFORMATION BE KEPT CONFIDENTIAL?
Your study records will be labelled with a code number, not your name. Only the study team, the sponsor, and regulators may see your records. Your privacy will be protected as required by law.

WILL I BE PAID? WILL IT COST ME ANYTHING?
You will receive compensation of 75 dollars for each completed visit to cover travel costs. The study medicine and study tests are provided at no cost to you.

IS MY PARTICIPATION VOLUNTARY?
Yes. Taking part is your choice. You may refuse to take part or withdraw at any time without penalty or loss of benefits to which you are otherwise entitled.

WHOM DO I CONTACT WITH QUESTIONS?
If you have questions about the study, contact the study doctor at the number on your study card. If you have questions about your rights as a research participant, contact the Institutional Review Board.

SIGNATURE
By signing below, you agree that you have read this form, your questions have been answered, and you voluntarily agree to take part in this study.
Signature of Participant ______________   Date ________
"""


def main() -> int:
    """Write the synthetic demo documents to data/samples/."""
    out = ROOT / "data" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    write_pdf(PROTOCOL, out / "01_ZX101_protocol_v3.pdf")
    write_docx(PROTOCOL, out / "02_ZX101_protocol_v3_SAME_CONTENT.docx")      # cross-format duplicate
    shutil.copyfile(out / "01_ZX101_protocol_v3.pdf", out / "03_ZX101_protocol_v3_COPY.pdf")  # exact duplicate
    write_docx(ICF, out / "04_ZX101_informed_consent_v2.docx")
    write_txt(ocr_noise(PROTOCOL, rate=0.25, seed=3), out / "05_ZX101_protocol_BAD_OCR.txt")
    write_pdf(truncate(PROTOCOL, keep=0.18), out / "06_ZX101_protocol_TRUNCATED.pdf")
    write_txt(inject_phi(PROTOCOL, n=4, seed=2), out / "07_ZX101_protocol_WITH_PHI.txt")
    write_pptx(PROTOCOL, out / "08_ZX101_protocol_slides.pptx")
    print(f"Synthetic demo documents written to {out}:")
    for f in sorted(out.iterdir()):
        print("  ", f.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
