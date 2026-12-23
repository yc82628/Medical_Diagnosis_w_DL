from __future__ import annotations
 
import json
from datetime import date
from pathlib import Path
 
 
def _ci(d):
    if not d or d.get("point") is None:
        return "—"
    return f"{d['point']:.3f} (95% CI {d['lo']:.3f}–{d['hi']:.3f})"
 
 
def _fmt(v, nd=3):
    return "—" if v is None else f"{v:.{nd}f}"
 
 
# Known datasets, matched against the CSV paths in the config. Licence and
# citation are what the card must carry when a model is trained or evaluated
# on them; "notes" are caveats that change how the numbers should be read.
DATASETS = {
    "deepdrid": {
        "name": "DeepDRiD (ISBI 2020), regular fundus images",
        "source": "https://github.com/deepdrdoc/DeepDRiD",
        "licence": "CC BY-SA 4.0 (share-alike: whether a trained model must be shared "
                   "under the same licence is legally unsettled; take advice before "
                   "commercial use)",
        "cite": "Liu R. et al. DeepDRiD: Diabetic Retinopathy -- Grading and Image "
                "Quality Estimation Challenge. Patterns 3(6), 2022.",
        "notes": ["Sites in China (Nicheng, Shanghai, national programme); 2 images per "
                  "eye, patient ids available, so the split and bootstrap are "
                  "patient-level.",
                  "Graders rated about half the images not diagnosable; graded ones were "
                  "kept, as in the challenge."],
    },
    "idrid": {
        "name": "IDRiD, disease grading",
        "source": "https://zenodo.org/records/17219542 (original: IEEE DataPort, "
                  "doi:10.21227/H25W98)",
        "licence": "CC BY 4.0",
        "cite": "Porwal P. et al. Indian Diabetic Retinopathy Image Dataset (IDRiD). "
                "IEEE DataPort, 2018.",
        "notes": ["Single clinic in India, different cameras from DeepDRiD.",
                  "No patient ids: each image is treated as its own patient, so if some "
                  "patients contributed both eyes the confidence intervals are somewhat "
                  "too narrow.",
                  "Referable prevalence ~63%, far above a screening population (8-25%), "
                  "so PPV/NPV here do not transfer; sensitivity and specificity do."],
    },
    "aptos": {
        "name": "APTOS 2019 Blindness Detection",
        "source": "https://www.kaggle.com/competitions/aptos2019-blindness-detection",
        "licence": "Kaggle competition rules: NON-COMMERCIAL use only, no redistribution",
        "cite": "APTOS 2019 Blindness Detection, Kaggle.",
        "notes": [],
    },
    "demo_data": {
        "name": "Synthetic demo data (make_demo_data.py)",
        "source": "generated locally", "licence": "n/a", "cite": "",
        "notes": ["Synthetic. Numbers measured on it mean nothing clinically."],
    },
}


def _dataset_for(csv_path):
    if not csv_path:
        return None
    low = str(csv_path).lower().replace("\\", "/")
    for key, meta in DATASETS.items():
        if key in low:
            return meta
    return {"name": str(csv_path), "source": "unknown", "licence": "unknown -- check "
            "before use", "cite": "", "notes": []}


def _grade34_share(csv_path, grade_col):
    """Share of ICDR 3-4 in the training labels, or None if unavailable."""
    try:
        import pandas as pd
        g = pd.read_csv(csv_path)[grade_col]
        return float((g >= 3).mean())
    except Exception:                                   # noqa: BLE001
        return None


def _gate(d):
    """(failures, checked) from the same acceptance gate the service applies."""
    try:
        from config import CONFIG
        from predictor import acceptance_failures, file_sha256
        ck = Path(CONFIG.train.save_path)
        sha = file_sha256(ck) if ck.exists() else ""
        return acceptance_failures(d, sha, d.get("preprocess_fingerprint"),
                                   CONFIG.acceptance), True
    except Exception as e:                              # noqa: BLE001
        return [f"could not run the gate: {e}"], False


def _pct(v):
    return "—" if v is None else f"{100 * v:.1f}%"


def _ci_pct(d):
    if not d or d.get("point") is None:
        return "—"
    return f"{100 * d['point']:.1f}% ({100 * d['lo']:.1f}–{100 * d['hi']:.1f})"


def _dme_section(eval_path="artifacts/dme_eval.json",
                 checkpoint="checkpoints/dme_model.pt") -> list[str]:
    """Maculopathy model: cross-validated performance and its status."""
    p = Path(eval_path)
    if not p.exists():
        return []
    m = json.loads(p.read_text())
    cv = (m.get("cross_validation") or {})
    o = cv.get("oof") or {}
    ci = lambda d: (f"{d['point']:.3f} (95% CI {d['lo']:.3f}–{d['hi']:.3f})"
                    if d and d.get("point") is not None else "—")
    status = m.get("status", "experimental")
    L = ["## Maculopathy (experimental)" if status != "validated" else "## Maculopathy", "",
         "Exudates within one disc diameter of the macula centre: IDRiD's "
         "*risk of macular edema* grade 2, the usual screening proxy. Not an OCT "
         "diagnosis of macular oedema.", "",
         f"Trained on IDRiD ({m.get('n_train', '—')} gradable images, CC BY 4.0), "
         f"starting from the DR model's feature extractor. Measured by "
         f"{cv.get('folds', '—')}-fold cross-validation: each fold chose its epoch "
         f"and threshold on its own inner validation split, then scored its "
         f"held-out fold (test-time augmentation: {cv.get('tta', '—')}).", "",
         "| Out-of-fold metric | Value |", "|---|---|",
         f"| Images / referable maculopathy | {o.get('n', '—')} / {o.get('positives', '—')} "
         f"({_fmt(o.get('prevalence'))}) |",
         f"| AUROC | {ci(o.get('auroc_ci'))} |",
         f"| Sensitivity | {ci(o.get('sensitivity_ci'))} |",
         f"| Specificity | {ci(o.get('specificity_ci'))} |",
         f"| Missed referable maculopathy | **{o.get('fn', '—')}** of {o.get('positives', '—')} |",
         "",
         f"**Status: {status}.** "]
    if status != "validated":
        L[-1] += ("Cross-validation within one clinic cannot show what happens at "
                  "another, and no second dataset with these labels is available "
                  "here. Until an external, different-site evaluation passes, the "
                  "platform shows the result to graders as advice only; it never "
                  "changes a referral decision.")
    L += ["",
          "In IDRiD every eye with referable maculopathy also has DR grade 2 or "
          "worse, so the DR model already refers them: here the maculopathy result "
          "adds the *reason* (central vision at risk, often more urgent) rather than "
          "extra referrals. Eyes with maculopathy but mild DR are exactly where it "
          "would add referrals, and this data has none, so that case is untested.",
          "",
          "No patient identifiers in IDRiD: if a patient contributed both eyes, they "
          "may sit in different folds, making the cross-validated figures slightly "
          "optimistic.", ""]
    ck = Path(checkpoint)
    if ck.exists() and m.get("checkpoint_sha256"):
        from predictor import file_sha256
        if file_sha256(ck) != m["checkpoint_sha256"]:
            L += ["> **Stale:** these figures were measured for a different maculopathy "
                  "checkpoint than the one now in `checkpoints/`.", ""]
    return L


def _lesion_section(eval_path="artifacts/lesion_eval.json",
                    checkpoint="checkpoints/lesion_model.pt") -> list[str]:
    """Lesion finder: what it finds, what it misses, and marks on healthy eyes."""
    from lesion_model import LESIONS
    p = Path(eval_path)
    if not p.exists():
        return []
    m = json.loads(p.read_text())
    t, nh = m.get("test") or {}, m.get("n_train_healthy") or {}

    def pc(k, n, ci=None):
        if not n:
            return "—"
        c = f"; 95% CI {100 * ci['lo']:.0f}–{100 * ci['hi']:.0f}" if ci and ci.get("lo") is not None else ""
        return f"{100 * k / n:.0f}% ({k} of {n}{c})"

    L = ["## Lesion finder (experimental)", "",
         "Outlines possible signs of diabetic retinopathy on the photo when a grader asks "
         "(`lesion_model.py`). **An aid to looking, never a decision:** it is not an input to "
         "the referral result, whatever it finds or misses.", "",
         f"Trained on IDRiD's expert outlines ({m.get('n_train_outlined', '—')} photos, CC BY "
         f"4.0), plus photos graded *no apparent retinopathy* ({nh.get('idrid', '—')} from "
         f"IDRiD, {nh.get('deepdrid', '—')} from DeepDRiD, another country's cameras), because "
         f"every outlined photo has disease. Thresholds were chosen on "
         f"out-of-fold predictions of the training photos ({(m.get('cross_validation') or {}).get('folds', '—')}"
         f"-fold): the best balance of found and correct marks that leaves at least 95% of "
         f"healthy eyes from each source without a mark of that type.", "",
         f"Held-out test, the publishers' split: {t.get('n_outlined', '—')} outlined photos and "
         f"{t.get('n_healthy', '—')} healthy ones.", "",
         "| Sign | Lesions found | Marks that are right | Photos with the sign where it was "
         "found | Healthy eyes marked | Pixel AP |", "|---|---|---|---|---|---|"]
    for les in LESIONS:
        r = (t.get("lesions") or {}).get(les.key)
        if not r:
            continue
        L.append(f"| {les.name} | {pc(r['found'], r['true_lesions'], r.get('sensitivity_ci'))} | "
                 f"{pc(r['right'], r['marks'], r.get('precision_ci'))} | "
                 f"{r['photos_with_found']} of {r['photos_with']} | "
                 f"{r['healthy_marked']} of {t.get('n_healthy')} | {_fmt(r['average_precision'])} |")
    L += ["", f"Healthy eyes with any mark at all: **{t.get('healthy_with_any_mark')} of "
              f"{t.get('n_healthy')}**, of which "
              f"{t.get('healthy_with_any_mark_beyond_specks')} had a mark anywhere other than at a "
              f"known speck on this camera. The rest is dust: the same dot at the same pixel in "
              f"different patients, which looks exactly like a microaneurysm. It still counts as "
              f"a false mark here, because a grader would see it. A mark is right when it touches an expert outline; "
              f"intervals resample photos. *Pixel AP* is the IDRiD challenge's measure, here at "
              f"{(m.get('input') or {}).get('image_size')} px rather than full size.", ""]
    oc = m.get("other_camera") or {}
    if oc:
        h, r = oc["healthy"], oc["referable"]
        L += [f"On another country's cameras (DeepDRiD, patients it never saw, one gradable "
              f"photo each; no outlines exist there, so only this much can be checked): marks appeared on "
              f"**{h['any_mark']} of {h['n']}** eyes graded healthy and **{r['any_mark']} of "
              f"{r['n']}** graded referable.", ""]
    d = m.get("dust_check") or {}
    if d:
        h, o, c = d["idrid_healthy"], d["idrid_outlined"], d["true_lesions_on_dusty_camera"]
        w, r = d["deepdrid_healthy"], d["deepdrid_referable"]
        L += ["### Camera-dust check", "",
              "The figures above are the finder alone. In the service, `camera_dust.py` compares "
              "each photo with recent photos of other patients from the same camera (10 to 20 of "
              "them). A dark spot at the same pixel in at least 80% of them is dust: marks there "
              "are drawn in grey, are not counted, and are never hidden. Its limits were set on "
              "training photos; with fewer than 10 patients, or photos of different sizes, it "
              "does nothing.", "",
              f"- IDRiD healthy eyes with any mark: {h['marked_before']} of {h['n']} without it, "
              f"**{h['marked_after']} of {h['n']}** with it.",
              f"- IDRiD outlined photos: all {o['marked_after']} of {o['n']} still marked; "
              f"{o['specks']} marks called dust, {o['specks_on_true_lesion']} of them touching an "
              f"expert outline.",
              f"- Chance of a real red lesion lying on a speck and turning grey, on this very "
              f"dusty camera: {100 * c['called_dust'] / c['n']:.1f}% of the outlined training "
              f"lesions.",
              f"- DeepDRiD: no dust found and nothing changed ({w['checked'] + r['checked']} of "
              f"{w['n'] + r['n']} photos had enough same-size photos to compare).", "",
              "This is one dusty camera. The IDRiD test photos were used a third time for it.", ""]
    L += ["These are the second version's numbers. The first was trained without healthy "
          "DeepDRiD eyes and marked 63 of 80 of them (lens glare as cotton-wool spots, the "
          "macula as a haemorrhage), so it was not used. Those patients became training "
          "patients and the DeepDRiD figures above come from others; the IDRiD test photos, "
          "however, were looked at for both versions.", ""]
    L += ["The cut-offs are strict so that healthy eyes stay clean. The cost is that most "
          "individual lesions go unmarked: read a mark as *this kind of sign is here*, never "
          "the marks as a count.", ""]
    L += ["Limits: very few training photos, from one clinic and one camera; lesion outlines are "
          "one expert group's opinion; small signs are often missed, so an unmarked photo is not "
          "a healthy eye. It does not look for new vessels, the sign that defines proliferative "
          "disease.", ""]
    ck = Path(checkpoint)
    if ck.exists() and m.get("checkpoint_sha256"):
        from predictor import file_sha256
        if file_sha256(ck) != m["checkpoint_sha256"]:
            L += ["> **Stale:** these figures were measured for a different lesion checkpoint "
                  "than the one now in `checkpoints/`.", ""]
    return L


def _recapture_lines(m: dict, served: dict | None = None,
                     explainer: bool = False) -> list[str]:
    """
    Held-out performance of the sub-score heads that name a rejection's cause.
    `explainer`: m is a second model's evaluation, whose heads explain the
    rejections of the gate described above (quality_model.ExplainedQualityGate).
    """
    from quality_model import PROBLEM_DEFINITION

    subs = m.get("subscores") or {}
    ra = ((m.get("as_explainer") or {}).get("recapture_reasons_test") if explainer
          else m.get("recapture_reasons_test")) or {}
    if not subs:
        return []
    how = ("A second model names the likely cause when the gate above rejects an image, "
           "so the photographer knows what to fix before retaking. It shares the gate's "
           f"patient split and input; its {m.get('backbone')} backbone learns DeepDRiD's "
           "graders' sub-scores (clarity, field definition, artefact) as three ordinal "
           "heads alongside the overall rating. It runs only on rejected images and never "
           "decides: gradability is the gate's threshold above, and the table at the end "
           "of this section shows why." if explainer else
           "When the model rejects an image it also names the likely cause, so the "
           "photographer knows what to fix before retaking. Three ordinal heads on the same "
           "backbone learn DeepDRiD's graders' sub-scores (clarity, field definition, "
           "artefact) alongside the overall rating.")
    L = ["### Recapture reasons", "",
         how + " A cause is named only when its "
         "probability reaches its own threshold, chosen on validation (Youden's J) and "
         "frozen; when none does, the reason says no single cause stood out. The "
         "sub-scores never decide: the gradable decision is the overall threshold above.",
         "", "Held-out test (same patients as above):", "",
         "| Reason given | Counts as a problem | Test images with the problem | AUROC "
         "| Sensitivity / specificity | Weighted κ, full grade |",
         "|---|---|---|---|---|---|"]
    for k, r in subs.items():
        t = r.get("test") or {}
        L.append(f"| {str(r.get('problem', k)).capitalize()}: {r.get('fix', '')} "
                 f"| {r.get('problem_definition') or PROBLEM_DEFINITION.get(k, '—')} "
                 f"| {t.get('n_problem', '—')} of {t.get('n', '—')} "
                 f"| {_ci(t.get('auroc_ci')) if t.get('auroc_ci') else _fmt(t.get('auroc'))} "
                 f"| {_pct(t.get('sensitivity'))} / {_pct(t.get('specificity'))} "
                 f"| {_fmt(t.get('weighted_kappa'))} |")
    L.append("")
    if ra.get("n_gate_rejected"):
        L += [f"Of the {ra['n_gate_rejected']} test images the gate rejected, "
              f"{_pct(ra.get('named_a_cause'))} were given a cause. For "
              f"**{_pct(ra.get('top_cause_confirmed'))}** of those the first cause named is "
              f"one the graders also scored as a problem "
              f"({_pct(ra.get('any_named_cause_confirmed'))} for any cause named). "
              f"The graders scored at least one sub-score problem on "
              f"{_pct(ra.get('human_saw_a_subscore_problem'))} of the images the gate "
              f"rejected. Causes named, several per image possible: "
              + ", ".join(f"{(subs.get(k) or {}).get('problem', k)} {n}"
                          for k, n in (ra.get("per_cause_named") or {}).items())
              + ". Blur and artefacts usually come together (DeepDRiD graders' Spearman "
              "correlation between clarity and artefact is -0.59 on all 2,000 images), "
              "so both are often named."
              + (" The off-centre head is the weakest and seldom fires on rejected "
                 "images, so a rejected off-centre photo is usually not told to re-centre."
                 if (ra.get("per_cause_named") or {}).get("field_definition", 0)
                 < 0.1 * ra["n_gate_rejected"] else ""), ""]
    b = m.get("single_task_before") or {}
    bv, bt, bs = b.get("validation") or {}, b.get("test") or {}, b.get("served") or {}
    v, t = m.get("validation") or {}, m.get("test") or {}
    if bt:
        L += [("Why the single-task model decides and the multi-task one only explains: "
               "on the test set, adding the heads caught fewer ungradable images. Same "
               "patients and the same threshold rule:" if explainer else
               "Effect of adding the heads on the overall decision, same patients and the "
               "same threshold rule:"), "",
              "| | Single-task model before | With sub-score heads |", "|---|---|---|",
              f"| Validation AUROC / caught / false rejects | {_fmt(bv.get('auroc'))} / "
              f"{_pct(bv.get('catch_rate'))} / {_pct(bv.get('false_reject_rate'))} | "
              f"{_fmt(v.get('auroc'))} / {_pct(v.get('catch_rate'))} / "
              f"{_pct(v.get('false_reject_rate'))} |",
              f"| Test AUROC / caught / false rejects | {_fmt(bt.get('auroc'))} / "
              f"{_pct(bt.get('catch_rate'))} / {_pct(bt.get('false_reject_rate'))} | "
              f"{_fmt(t.get('auroc'))} / {_pct(t.get('catch_rate'))} / "
              f"{_pct(t.get('false_reject_rate'))} |", ""]
        if bs and served:
            L[-1:-1] = [f"| As served: caught / false rejects | {_pct(bs.get('catch_rate'))} / "
                        f"{_pct(bs.get('false_reject_rate'))} ({bs.get('false_rejects')}) | "
                        f"{_pct(served.get('catch_rate'))} / "
                        f"{_pct(served.get('false_reject_rate'))} "
                        f"({served.get('false_rejects')}) |"]
        L += ["The threshold rests on about ten accepted validation images (5% of "
              f"{v.get('n_human_accept', 'about 190')}), so the caught and false-reject "
              "rates at it are coarse: read a difference against the intervals in the "
              "first table, not as a point change.", ""]
    return L


def _explainer_lines(explainer_eval, explainer_checkpoint, gate_checkpoint) -> list[str]:
    """Recapture reasons from a second model (quality_model.ExplainedQualityGate)."""
    from quality_model import QUALITY_EXPLAINER, QUALITY_EXPLAINER_EVAL

    xe = Path(explainer_eval or QUALITY_EXPLAINER_EVAL)
    xc = Path(explainer_checkpoint or QUALITY_EXPLAINER)
    if not xe.exists() or not xc.exists():
        return []
    x = json.loads(xe.read_text())
    if not (x.get("as_explainer") or {}).get("recapture_reasons_test"):
        return [f"> **Not measured:** `{xc}` names the causes of rejections, but how well it "
                f"does so with this gate has not been measured. Run "
                f"`python quality_model.py --evaluate-explainer`.", ""]
    from predictor import file_sha256
    L = []
    ax = x["as_explainer"]
    if (file_sha256(xc) != ax.get("explainer_checkpoint_sha256")
            or (Path(gate_checkpoint).exists()
                and file_sha256(gate_checkpoint) != ax.get("gate_checkpoint_sha256"))):
        L += [f"> **Stale:** the recapture numbers below were measured on other "
              f"checkpoints. Re-run `python quality_model.py --evaluate-explainer`.", ""]
    return L + _recapture_lines(x, None, explainer=True)


def _quality_section(model_eval="artifacts/quality_model_eval.json",
                     classical_eval="artifacts/quality_gate_validation.json",
                     checkpoint=None,
                     served_eval="artifacts/quality_gate_validation_served.json",
                     explainer_eval=None, explainer_checkpoint=None) -> list[str]:
    """The image-quality gate: learned model vs classical checks, as measured."""
    from quality_model import QUALITY_CHECKPOINT

    me, ce = Path(model_eval), Path(classical_eval)
    q = json.loads(ce.read_text()) if ce.exists() else None
    if q and q.get("quality_source", "classical") != "classical":
        q = None                    # that file measured the learned gate, not this row
    if not me.exists() and not q:
        return []
    L = ["## Image-quality gate", ""]

    if me.exists():
        m = json.loads(me.read_text())
        t, c, s = m.get("test") or {}, m.get("classical_test") or {}, m.get("split") or {}
        ts = s.get("test") or {}
        L += [f"A learned quality model ({m.get('backbone')}, {m.get('image_size')} px, "
              f"`quality_model.py`) decides gradability, trained on human quality "
              f"ratings (`{'/'.join(Path(str(m.get('labels'))).parts[-2:])}`). Patients were split "
              f"{(s.get('train') or {}).get('patients', '—')} train / "
              f"{(s.get('val') or {}).get('patients', '—')} validation / "
              f"{ts.get('patients', '—')} test; no patient is in more than one.", "",
              f"Its threshold (P(ungradable) ≥ **{_fmt(m.get('threshold'), 3)}**) was "
              f"chosen on validation so that at most "
              f"{_pct(m.get('max_false_reject_target'))} of human-accepted images are "
              f"rejected, then frozen. Held-out test, {t.get('n', '—')} images from "
              f"{ts.get('patients', '—')} patients ({t.get('n_human_reject', '—')} "
              f"human-rejected):", "",
              "| | Learned model | Classical checks |", "|---|---|---|",
              f"| AUROC (human reject = positive) | {_ci(t.get('auroc_ci'))} | "
              f"{_fmt(c.get('auroc_blur_var'))} (sharpness) |",
              f"| Human-rejected images caught | {_ci_pct(t.get('catch_rate_ci'))} | "
              f"{_pct(c.get('catch_rate'))} |",
              f"| Human-accepted images rejected | "
              f"{_ci_pct(t.get('false_reject_rate_ci'))} | "
              f"{_pct(c.get('false_reject_rate'))} |", "",
              "Intervals bootstrap patients. The classical checks (field of view, gross "
              "blur, exposure) still run as a backstop: the learned model can reject an "
              "image they pass, never pass one they reject.", ""]
        sv = json.loads(Path(served_eval).read_text()) if Path(served_eval).exists() else {}
        if sv.get("quality_source") == "learned":
            L += [f"As served (learned model plus backstop), on the {sv.get('n_images')} "
                  f"held-out images (`validate_quality_gate.py`, which leaves out every "
                  f"image the model saw): catches **{_pct(sv.get('catch_rate'))}** of "
                  f"human-rejected images and rejects **{_pct(sv.get('false_reject_rate'))}** "
                  f"of human-accepted ones ({sv.get('false_rejects')} of "
                  f"{sv.get('n_human_accept')}).", ""]
        ck = Path(checkpoint or QUALITY_CHECKPOINT)
        if ck.exists():
            from predictor import file_sha256
            if file_sha256(ck) != m.get("checkpoint_sha256"):
                L += [f"> **Stale:** `{ck}` is not the checkpoint these numbers were "
                      f"measured on. Re-run `quality_model.py`.", ""]
        if m.get("subscores"):
            L += _recapture_lines(m, sv if sv.get("quality_source") == "learned" else None)
        else:
            L += _explainer_lines(explainer_eval, explainer_checkpoint, ck)
        missed = None if t.get("catch_rate") is None else 1 - t["catch_rate"]
        L += [f"{_pct(missed)} of human-rejected test images still reach the DR model "
              "at this false-reject budget. The gate lowers that number; it does not remove "
              "the need for the abstention band and for human review of every "
              "output. Trained and tested on one source (DeepDRiD); not yet measured "
              "on other cameras.", ""]
    else:
        L += ["No learned quality model: the classical checks decide gradability on "
              "their own.", ""]

    if q:
        L += [f"Classical checks alone, against human gradability labels on "
              f"{q.get('n_images')} images (`validate_quality_gate.py --gate classical`):",
              "", "| | |", "|---|---|",
              f"| Human-rejected images the gate also rejects (catch rate) | "
              f"{_fmt(q.get('catch_rate'))} |",
              f"| Human-accepted images the gate rejects (false rejects) | "
              f"{_fmt(q.get('false_reject_rate'))} |",
              f"| Blur threshold in force when measured | "
              f"{(q.get('thresholds') or {}).get('min_blur_var', '—')} |", "",
              "They barely separate human-accepted from human-rejected images, so they "
              "are set to remove gross failures only.", ""]
    return L


def _site_section(site: dict, external: dict) -> list[str]:
    src = site.get("evaluation_half_under_source_profile") or {}
    its = site.get("internal_test_under_site_profile") or {}
    return [
        "### Site calibration",
        "",
        f"The external set was split once, by image and stratified on grade (seed "
        f"{site.get('split_seed')}), into a **calibration half** "
        f"({site.get('n_calibration')} images) and an **evaluation half** "
        f"({site.get('n_evaluation')} images). The calibrator, operating point and "
        f"abstention band served for this site were refitted on the calibration half "
        f"only. The evaluation half was read once, after the configuration was "
        f"frozen; model selection used DeepDRiD validation and the calibration half "
        f"(see *Domain-shift experiments*).",
        "",
        "| Same held-out evaluation half | Sensitivity | Specificity | ECE |",
        "|---|---|---|---|",
        f"| Source profile (no site step) | {_fmt(src.get('sensitivity'))} | "
        f"{_fmt(src.get('specificity'))} | {_fmt(src.get('ece'), 4)} |",
        f"| **Site profile (served)** | {_fmt(external.get('sensitivity'))} | "
        f"{_fmt(external.get('specificity'))} | {_fmt(external.get('ece'), 4)} |",
        "",
        "What this means for deployment:",
        "",
        "- **The model is not plug-and-play at a new site.** Its ranking of cases "
        "transfers; its probabilities and threshold do not. Every new site needs "
        "its own labelled calibration sample, graded to the reference standard, "
        "before results are used — and a held-out sample to confirm, as here.",
        f"- The site profile is specific to this site. On the internal test it gives "
        f"sensitivity {_fmt(its.get('sensitivity'))}, specificity "
        f"{_fmt(its.get('specificity'))}, ECE {_fmt(its.get('ece'), 4)} (reported, not "
        f"gated); the internal-test row above uses the source profile.",
        "- IDRiD has no patient ids, so the split is by image: if one patient "
        "contributed both eyes, they may sit on opposite halves, which flatters the "
        "evaluation half slightly.",
        _sens_interval_line(external),
        "",
    ]


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return c - h, c + h


def _sens_interval_line(external: dict) -> str:
    tp, fn = external.get("tp"), external.get("fn")
    if tp is None or fn is None:
        return "- The evaluation half is small, so its sensitivity is imprecise."
    lo, hi = _wilson(int(tp), int(tp) + int(fn))
    return (f"- The evaluation half is small: {int(tp) + int(fn)} referable images, so "
            f"its sensitivity has a 95% interval of {lo:.3f}–{hi:.3f} (Wilson). The "
            f"point estimate clears the gate; the interval does not rule out a true "
            f"sensitivity below the 0.85 floor. Confirm on a larger sample from the "
            f"deploying site before any use.")


def _experiments_section(path="artifacts/experiments/results.jsonl") -> list[str]:
    p = Path(path)
    if not p.exists():
        return []
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    if not rows:
        return []
    return [
        "## Domain-shift experiments",
        "",
        "Every configuration tried to close the external gap, failures included "
        "(`domain_experiments.py`). Scored on DeepDRiD validation and the external "
        "**calibration half** only — never on the internal test or the external "
        "evaluation half. *src cal*: calibrator and threshold from DeepDRiD validation, "
        "applied unchanged. *site cal*: refitted on the site, estimated by 2-fold "
        "cross-fitting inside the calibration half (mean ± sd over 5 shuffles). Each "
        "configuration was trained once, with no replicate run, so differences of "
        "about 0.02 AUROC or less should not be read as real.",
        "",
        *experiments_table(rows).splitlines(),
        "",
        "Configurations started or planned but not completed have no result and are "
        "not in the table; `README.md` (*Current results*) lists them.",
        "",
    ]


def experiments_table(rows: list[dict]) -> str:
    head = ("| Experiment | TTA | Val AUROC | Val spec@sens90 | Site AUROC | "
            "Sens (src cal) | ECE (src cal) | Sens (site cal) | Spec (site cal) | "
            "ECE (site cal) |")
    lines = [head, "|" + "---|" * 10]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['tta']} | {r['val_auroc']:.3f} | "
            f"{r['val_spec_at_sens90']:.3f} | {r['site_auroc_raw']:.3f} | "
            f"{r['src_sens']:.3f} | {r['src_ece']:.3f} | "
            f"{r['site_sens']:.3f} ± {r['site_sens_sd']:.3f} | {r['site_spec']:.3f} | "
            f"{r['site_ece']:.3f} ± {r['site_ece_sd']:.3f} |")
    return "\n".join(lines)


def build(eval_path="artifacts/evaluation.json", out_path="MODEL_CARD.md") -> str:
    p = Path(eval_path)
    if not p.exists():
        raise SystemExit(
            f"\n{p} not found.\n"
            f"Run the pipeline first:\n"
            f"    python train.py\n"
            f"    python calibrate.py\n"
            f"That writes the evaluation artifacts this card is generated from."
        )
    d = json.loads(p.read_text())
    internal = d.get("internal_test") or {}
    external = d.get("external_test")
    site = d.get("site_calibration") or {}
    L = []
 
    L += [
        "# Model Card — Diabetic Retinopathy Referral Triage",
        "",
        f"*Generated {date.today().isoformat()} from `{eval_path}`. "
        "Every number below is measured, not asserted.*",
        "",
        "> **RESEARCH SOFTWARE — NOT A MEDICAL DEVICE.** No regulatory clearance "
        "has been sought or obtained. Not for clinical use.",
        "",
        "## Intended use",
        "",
        "| | |",
        "|---|---|",
        "| Decision supported | Referral triage in a DR screening programme |",
        "| Target condition | Referable DR — ICDR grade 2 or worse |",
        "| Intended user | Trained grader or clinician within a screening programme |",
        "| Autonomy | None. Every output requires human review. |",
        "| Out of scope | Diagnosis, treatment planning, non-DR pathology "
        "(glaucoma, AMD, retinal detachment), diabetic macular oedema, "
        "non-fundus modalities, paediatric patients |",
        "",
        "See `INTENDED_USE.md` for the full scope statement.",
        "",
        "## Operating point",
        "",
        f"- Decision threshold: **{_fmt(d.get('operating_point'), 4)}** on calibrated "
        f"P(referable)",
        (f"- Chosen to achieve sensitivity ≥ **{_fmt(d.get('target_sensitivity'), 2)}** "
         f"on the **calibration half of the external site** ({site.get('n_calibration')} "
         f"images), then frozen — see *Site calibration* below"
         if site else
         f"- Chosen to achieve sensitivity ≥ "
         f"**{_fmt(d.get('target_sensitivity'), 2)}** on the validation split, then frozen"),
        f"- Calibration method: **{(d.get('calibration') or {}).get('method', 'none')}** "
        f"(selected empirically on held-out "
        f"{'site-calibration' if site else 'validation'} data)",
        f"- Test-time augmentation: **{d.get('tta') or 'none'}** (the served predictor "
        f"averages the same views)",
        "",
        ("The threshold was fitted on data that every reported number excludes. "
         if site else
         "The threshold was selected on validation and never on test. ") +
        "Sensitivity is "
        "treated as a constraint rather than a quantity to trade off: a missed "
        "referable case risks irreversible sight loss, while a false positive costs "
        "one appointment.",
        "",
        "## Performance — internal test set",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Cases | {internal.get('n', '—')} |",
        f"| Referable prevalence | {_fmt(internal.get('prevalence'))} |",
        f"| AUROC | {_ci(internal.get('auroc_ci'))} |",
        f"| Sensitivity | {_fmt(internal.get('sensitivity'))} |",
        f"| Specificity | {_fmt(internal.get('specificity'))} |",
        f"| Specificity @ sensitivity 0.90 | {_ci(internal.get('spec_at_sens_ci'))} |",
        f"| PPV / NPV | {_fmt(internal.get('ppv'))} / {_fmt(internal.get('npv'))} |",
        f"| Expected calibration error | {_fmt(internal.get('ece'), 4)} |",
        f"| Quadratic weighted kappa (grade 0–4) | {_fmt(internal.get('qwk'))} |",
        f"| Referable cases missed | **{internal.get('fn', '—')}** |",
        "",
        "Confidence intervals bootstrap **patients**, not images. Resampling images "
        "from a dataset where patients contribute two eyes treats correlated "
        "observations as independent and produces intervals that are too narrow.",
        "",
        "Accuracy is deliberately not reported. At this prevalence, always "
        "predicting 'not referable' would score "
        f"{100*(1-internal.get('prevalence', 0)):.0f}% while being clinically useless.",
        "",
    ]
 
    # ---- external ----------------------------------------------------------
    L.append("## Performance — external validation")
    L.append("")
    if external:
        L += [
            "Evaluated on a **different data source** — different camera and "
            "population from training.",
            "",
            "| Metric | Internal | External |",
            "|---|---|---|",
            f"| AUROC | {_ci(internal.get('auroc_ci'))} | {_ci(external.get('auroc_ci'))} |",
            f"| Sensitivity | {_fmt(internal.get('sensitivity'))} | "
            f"{_fmt(external.get('sensitivity'))} |",
            f"| Specificity | {_fmt(internal.get('specificity'))} | "
            f"{_fmt(external.get('specificity'))} |",
            f"| PPV / NPV | {_fmt(internal.get('ppv'))} / {_fmt(internal.get('npv'))} | "
            f"{_fmt(external.get('ppv'))} / {_fmt(external.get('npv'))} |",
            f"| Expected calibration error | {_fmt(internal.get('ece'), 4)} | "
            f"{_fmt(external.get('ece'), 4)} |",
            f"| Quadratic weighted kappa | {_fmt(internal.get('qwk'))} | "
            f"{_fmt(external.get('qwk'))} |",
            f"| Cases / referable prevalence | {internal.get('n','—')} / "
            f"{_fmt(internal.get('prevalence'))} | {external.get('n','—')} / "
            f"{_fmt(external.get('prevalence'))} |",
            f"| Missed referable | {internal.get('fn','—')} | {external.get('fn','—')} |",
            "",
        ]
        if site:
            L += [
                f"Internal: the source profile (calibration and operating point fitted "
                f"on DeepDRiD validation). External: the **site profile**, measured on "
                f"the {site.get('n_evaluation')} held-out images of the external set "
                f"that no calibration, threshold, band or model choice was fitted on.",
                "",
            ]
        else:
            L += ["Same frozen operating point and calibration on both: nothing was "
                  "refitted on the external set.", ""]
        a = (internal.get("auroc_ci") or {}).get("point")
        b = (external.get("auroc_ci") or {}).get("point")
        if a is not None and b is not None:
            L += [f"AUROC change internal → external: **{b - a:+.3f}**.", ""]
        L += ["**The external figures are the ones to rely on.** Internal test "
              "performance on a random split of a single source systematically "
              "overstates what happens at a new site.", ""]
        if site:
            L += _site_section(site, external)
    else:
        L += [
            "> **None performed.** This model has never been evaluated on data from "
            "a source other than its training set.",
            "",
            "This is the most important limitation on this card. A random split of a "
            "single dataset shares camera hardware, capture protocol, operator "
            "technique, and patient population with the training data, so it cannot "
            "detect the failure mode that matters most: degradation at a new site. "
            "Published DR models commonly lose 0.05–0.15 AUROC on external data.",
            "",
            "**Every figure above should be treated as provisional and optimistic "
            "until external validation is run.**",
            "",
        ]

    L += _experiments_section()

    # ---- acceptance gate ---------------------------------------------------
    fails, checked = _gate(d)
    L += ["## Acceptance gate", ""]
    if checked and not fails:
        L += ["**PASSED** every criterion in `config.AcceptanceConfig`. The service "
              "will load this model.", ""]
    else:
        L += ["**NOT PASSED.** The service will not load this model; it runs in "
              "labelled DEMO mode instead. Failed criteria:", ""]
        L += [f"- {f}" for f in fails]
        L += ["", "These are floors that catch an unready model, not a clinical claim. "
              "Do not lower them to make a model pass.", ""]

    # ---- data --------------------------------------------------------------
    try:
        from config import CONFIG
        dc = CONFIG.data
        sets = [("Training / validation / internal test", dc.csv_path)]
        if dc.external_csv_path:
            sets.append(("External test", dc.external_csv_path))
    except Exception:                                   # noqa: BLE001
        sets = []
    if sets:
        L += ["## Data", "", "| Role | Dataset | Licence |", "|---|---|---|"]
        metas = [(role, _dataset_for(path)) for role, path in sets]
        for role, meta in metas:
            L.append(f"| {role} | {meta['name']} ({meta['source']}) | {meta['licence']} |")
        L.append("")
        for role, meta in metas:
            if meta["cite"]:
                L.append(f"- **Cite ({role.lower()}):** {meta['cite']}")
            L += [f"- {n}" for n in meta["notes"]]
        L.append("")

    # ---- quality gate validation ------------------------------------------
    L += _quality_section()
    L += _dme_section()
    L += _lesion_section()

 
    # ---- abstention --------------------------------------------------------
    ab = d.get("abstention") or []
    if ab:
        L += ["## Abstention and coverage", "",
              "The system can decline to decide and route a case to a human grader. "
              + ("The band is fitted on the site's calibration half and measured on its "
                 "held-out evaluation half." if site else
                 "The band is fitted on validation and measured on the internal test set."),
              "",
              "| Coverage | Cases auto-decided | Sent to human | Sensitivity | Specificity |",
              "|---|---|---|---|---|"]
        for r in ab:
            L.append(
                f"| {r.get('target_coverage', 0)*100:.0f}% | {r.get('n_retained','—')} | "
                f"{r.get('n_referred_to_human','—')} | {_fmt(r.get('sensitivity'))} | "
                f"{_fmt(r.get('specificity'))} |")
        L += ["",
              "Retained-set performance must always be read alongside coverage. "
              "Performance on retained cases alone is trivially inflated by "
              "abstaining on everything difficult.", ""]
 
    # ---- subgroups ---------------------------------------------------------
    L += ["## Subgroup performance", ""]
    subs = d.get("subgroups") or []
    if subs:
        L += ["Measured at the **shared** operating point. Using a per-subgroup "
              "threshold would conceal precisely the disparity being looked for.",
              "",
              "| Attribute | Group | n | Positives | Sensitivity | Specificity | AUROC | |",
              "|---|---|---|---|---|---|---|---|"]
        for s in subs:
            flag = "⚠ inconclusive" if s.get("underpowered") else ""
            L.append(
                f"| {s.get('attribute')} | {s.get('group')} | {s.get('n')} | "
                f"{s.get('n_positive')} | {_fmt(s.get('sensitivity'))} | "
                f"{_fmt(s.get('specificity'))} | {_fmt(s.get('auroc'))} | {flag} |")
        if any(s.get("underpowered") for s in subs):
            L += ["", "Rows marked inconclusive have too few positive cases for a "
                  "stable estimate. They are reported as unmeasured, not as evidence "
                  "of fairness."]
        L.append("")
    else:
        L += ["> **Not measured.** The dataset carried no age, sex, ethnicity, or "
              "device metadata, so performance disparities cannot be detected.",
              "",
              "Absence of measurement is not evidence of fairness. Documented "
              "disparities in retinal and dermatological imaging models make this a "
              "material gap, not a formality.", ""]
 
    def _severe_line():
        try:
            from config import CONFIG
            share = _grade34_share(CONFIG.data.csv_path, CONFIG.data.grade_col)
        except Exception:                               # noqa: BLE001
            share = None
        if share is None:
            return ("- **Severe grades.** ICDR 3 and 4 are rare in screening "
                    "populations, so estimates at the severe end have wide intervals.")
        return (f"- **Grade mix.** ICDR 3-4 make up {share:.0%} of the training labels "
                f"-- far more than in a screening population, where they are often "
                f"under 3%. Performance on a real screening mix must be measured, "
                f"not assumed.")

    # ---- limitations -------------------------------------------------------
    L += [
        "## Limitations",
        "",
        "- **Label ceiling.** Performance cannot exceed the quality of the reference "
        "grades. Human inter-grader agreement on ICDR is typically κ 0.6–0.8, which "
        "bounds any achievable metric.",
        _severe_line(),
        "- **Ungradable images.** Routed to human review, never scored as negative. "
        "In real programmes 5–20% of captures are ungradable.",
        "- **Saliency maps are debugging tools, not explanations.** Any saliency "
        "shown in an interface must be labelled as such.",
        "- **Single-image model.** The model scores each image alone, without prior "
        "images or patient history. The platform combines both eyes into a visit "
        "decision (refer if either eye is referable), but the model never sees the "
        "fellow eye.",
        "- **No maculopathy.** Diabetic macular oedema is not assessed, although many "
        "screening programmes refer on it.",
        "",
        "## Provenance",
        "",
        "| | |",
        "|---|---|",
        f"| Preprocessing fingerprint | `{d.get('preprocess_fingerprint','—')}` |",
        f"| Calibration | `{json.dumps((d.get('calibration') or {}).get('method'))}`"
        f"{' (site profile)' if site else ''} |",
        f"| Test-time augmentation | `{d.get('tta') or 'none'}` |",
        f"| Evaluation artifact | `{eval_path}` |",
        "",
        "The preprocessing fingerprint is stored inside the model checkpoint and "
        "verified at load time. A mismatch is a hard error, because silent "
        "train/serve skew degrades a model without producing any error message.",
        "",
        "## Regulatory status",
        "",
        "None. Software informing a clinical decision is a medical device — EU MDR "
        "(likely Class IIa+), plus EU AI Act high-risk obligations, or FDA 510(k) in "
        "the US. This model has no clearance, no ISO 13485 quality system, and no "
        "clinical evaluation. The research-use boundary is a real constraint, not a "
        "disclaimer.",
    ]
 
    text = "\n".join(L)
    Path(out_path).write_text(text, encoding="utf-8")
    print(f"Wrote {out_path} ({len(text.splitlines())} lines)")
    if not external:
        print("\n  NOTE: no external validation found. The card states this "
              "prominently, as it should.")
    return text
 
 
if __name__ == "__main__":
    build()
 