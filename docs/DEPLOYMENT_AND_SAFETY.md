# Path from prototype to clinical use

This software is a decision-support research prototype. "Deployable to the medical field"
means the steps below, not just hosting an API.

## 1. Technical validation (before any clinical contact)
1. Run the pipeline with patient-level splits; report accuracy with 95% CIs, per-class recall,
   tumour-vs-none sensitivity, ECE, and the leaky-split control gap.
2. **External validation**: test on MRI from a hospital/scanner never seen in training. Expect a
   drop versus internal numbers; the paper's reference audit saw about 91% honest accuracy, not 95-99%.
3. Subgroup checks: age, sex, scanner, field strength, tumour size, slice position.
4. Failure analysis: review every false negative (tumour called "notumor") with a radiologist.
5. Robustness: motion artefact, different contrast, non-brain or wrong-sequence images
   (add an input-type/out-of-distribution gate; the current code only uses a confidence threshold).

## 2. Known limits of this design
- 2D single slice, T1-contrast-style data; real workflow is multi-sequence 3D. Add study-level
  aggregation (mean softmax over slices) before any pilot.
- 4 classes only; cannot say "other pathology" (metastasis, abscess, normal variants).
- Classification only: no segmentation, grading or treatment advice.
- Grad-CAM is not proof the model looks at the tumour.

## 3. Regulation and governance (India)
- Diagnostic AI software is Software as a Medical Device: CDSCO approval under the Medical
  Devices Rules, 2017 is required before clinical use; follow ISO 13485 / IEC 62304 /
  ISO 14971 (risk management). Confirm current requirements with a regulatory consultant.
- Prospective study needs Institutional Ethics Committee approval and, if applicable, consent;
  follow ICMR AI-in-healthcare guidelines.
- Patient data: comply with the Digital Personal Data Protection Act, 2023; de-identify DICOM
  (strip PatientName/ID/DOB tags) before it reaches the model.

## 4. Hospital integration
- Input via DICOM/PACS (Orthanc or the hospital PACS -> this API); show output as a secondary
  read alongside the study, never auto-writing into the final report.
- Run on-premise or in a private VPC; TLS, API keys/SSO, role-based access, audit log
  (already logs class/confidence only).
- Keep the doctor in control: confidence shown, low-confidence cases flagged, override recorded.

## 5. Monitoring after launch
Track input distribution drift, flag rate, doctor-agreement rate, and periodic re-audit with
labelled cases. Version every model (`meta.json`) and keep a rollback.

## 6. Suggested rollout
Retrospective validation -> silent shadow mode (model runs, clinicians do not see output) ->
supervised pilot with ethics approval -> regulatory clearance -> limited release.
