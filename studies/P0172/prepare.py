"""P0172: establish what is publicly downloadable, and whether the matrix that goes *into* the harmonisation
step can be obtained or regenerated.  The step under test is ComBat, whose input is the per-subject spatially
constrained ICA feature vector (28 component-level means, or the ~6000 voxel-wise z-scores of the selected
components).  This script only probes and records; it does not download imaging data, because the probe shows
there is nothing to download that would make the test possible (see notes.md).

usage: python studies/P0172/prepare.py
writes /home/ubuntu/rba-experiments4/studies/P0172/availability.json
"""
import json, shutil, subprocess, zipfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen, Request

OUT = Path(__file__).parent
SRC = Path("/data/rba4/src/P0172")

S3 = "https://s3.amazonaws.com/fcp-indi/?list-type=2&prefix={}&delimiter=/&max-keys=100"

def s3_prefixes(prefix):
    try:
        with urlopen(Request(S3.format(quote(prefix, safe="/")), headers={"User-Agent": "curl/8"}), timeout=60) as r:
            body = r.read().decode()
    except Exception as e:
        return {"error": str(e)}
    import re
    return sorted(set(re.findall(r"<Prefix>([^<]*)</Prefix>", body)))


def main():
    rep = {}
    rep["released_code_files"] = sorted(str(p.relative_to(SRC)) for p in SRC.rglob("*")
                                        if p.is_file() and ".git" not in p.parts)
    z = SRC / "repo/Scripts.zip"
    rep["Scripts.zip_contents"] = zipfile.ZipFile(z).namelist() if z.exists() else []
    rep["released_code_contains_any_data_file"] = [
        n for n in rep["Scripts.zip_contents"] if n.lower().endswith((".mat", ".csv", ".tsv", ".npy", ".h5"))]
    rep["inputs_the_released_scripts_expect"] = {
        "SVC_code/svc2_code_iterations.py":
            "D:/Talha_Imtiaz_Baig/New_Analysis/Combat_Combined_Sites_Result/New_High_accuracy_components/"
            "Reduced_features_8/Combat_DMN.mat, variable `combat_result` (already ComBat-harmonised)",
        "SVC_code/svc3_PL_code_iterations.py":
            "D:/Talha_Imtiaz_Baig/New_Analysis_2/Combat_VSN/Combat_Component_13/10_Features_3500/"
            "Combat_VSN_Comp_13.mat, variable `combat_result` (already ComBat-harmonised)",
        "Combat_code/doCombat.m":
            "<SITE>_Comp_<NN>.mat, variable `icomponent` = [diagnosis label | ICA spatial features] per site, and "
            "<SITE>_Variables.mat = [age gender] per site. These are the pre-ComBat matrices and none is released.",
    }
    # what ABIDE actually serves without an application or a login
    rep["public_abide"] = {
        "ABIDE_I": s3_prefixes("data/Projects/ABIDE/"),
        "ABIDE_I_Outputs": s3_prefixes("data/Projects/ABIDE/Outputs/"),
        "ABIDE_II": s3_prefixes("data/Projects/ABIDE2/"),
        "ABIDE_II_Outputs": s3_prefixes("data/Projects/ABIDE2/Outputs/"),
        "ABIDE_II_RawData_sites": s3_prefixes("data/Projects/ABIDE2/RawData/"),
    }
    rep["toolchain"] = {t: shutil.which(t) for t in ("matlab", "octave", "mlab", "spm")}
    rep["verdict"] = {
        "reason_code": "RAW_MISSING",
        "input_to_the_step_under_test": "per-subject spatially constrained ICA features, before ComBat",
        "public": False,
        "why": [
            "The data availability statement releases only the raw ABIDE I/II imaging and the SVM/ComBat scripts; "
            "no feature matrix, no component time courses and no intermediate file is published.",
            "The released ComBat script reads per-site <SITE>_Comp_<NN>.mat files that the repository states are "
            "not included; the released SVM scripts read files whose variable is already `combat_result`, i.e. "
            "the output of the step under test, so they cannot be used to test it.",
            "Regenerating the input would require the authors' DPARSFA (SPM/MATLAB) preprocessing and the GIFT "
            "toolbox's spatially constrained ICA with the NeuroMark template; neither MATLAB nor Octave is "
            "installed here and GIFT has no equivalent implementation, so the ICA feature extraction cannot be "
            "rerun on 996 subjects.",
            "Even the published derivatives do not close the gap: the Preprocessed Connectomes outputs exist for "
            "ABIDE I only (cpac, dparsf, ccs, niak), while ABIDE II publishes RawData plus fmriprep/mriqc/denoise "
            "outputs, and the cohort spans both releases (sites BNI, GU, NYU1, OHSU, SDSU, TCD-type ABIDE II "
            "sites alongside ABIDE I sites).",
            "No alternative cohort may be substituted (docs/subagent_brief.md step 3).",
        ],
    }
    (OUT / "availability.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
