# Find My Fit · CS566 Computer Vision
Tyler Seils — Fall 2026

## Reproducibility and scope
The bundled experiment is a NEW controlled study using procedural garment illustrations, not real consumer photographs. The October 29 report describes a different, smaller synthetic prototype. The original code was not available, so this is a new implementation, not a recreation of its exact metrics. DINOv2/MobileNetV3 are implemented as optional frozen feature extractors in `run_real.py`; the final LRVS-Fashion experiment uses pretrained MobileNetV3 and has been measured. Oracle annotations are not a garment detector.

### Setup (Python 3.10–3.13)
From `find-my-fit/source` in PowerShell, Terminal, or Bash:

```sh
python -m venv .venv
```
Windows: `.venv\Scripts\Activate.ps1` (or call `.venv\Scripts\python.exe` directly).
macOS/Linux: `source .venv/bin/activate`.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_experiment.py
python experiment.py --out ../assets --epochs 12 --seed 566 --train-identities 96 --test-identities 60
python analyze.py --assets ../assets
python retrieve.py ../assets/images/q010_high_full.jpg --method Fusion
```

The measured run used CPU, Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5 and OpenCV 4.13.0. Results may differ slightly across versions/devices. `experiment.py` creates `cnn.pt`, the full rankings, metrics, and thumbnails. `analyze.py` creates paired identity bootstrap intervals and figures. `retrieve.py` extracts actual features from a new image and regenerates the synthetic catalog. A manual `--bbox X0 Y0 X1 Y1` selects a garment crop. It cannot find a real clothing product online. Browser demo explores saved exact rankings; the live browser color-search widget computes approximate HSV similarity from JPEG previews, not the paper metrics.

### Real-photo evaluation — completed
DeepFashion2 access was delayed, so the measured study uses 240 LRVS-Fashion test product pairs (DOI 10.5281/zenodo.11189943). No raw photos are redistributed. The original DeepFashion2 evaluator remains an unmeasured optional extension. Run `python -m pip install pyarrow` then `python prepare_lrvs.py` from a working directory with internet access. Consult `data_helper_readme.txt` for the exported ZIP. Extract it locally and run from `source`:

```sh
python run_lrvs.py --root /path/to/extracted/data --out ../assets/real
```

The root must contain manifest.csv, query/, gallery/, and mobilenet_v3_small-047dcff4.pth. This measured subset is not the official benchmark; it uses query-only heuristic crops, known category priors, no extra distractors, no ground-truth masks, and no tuning. Results, exact rankings, selected manifest, and paired intervals are saved under assets/real. The site and slides report the measured real results separately. No DINOv2 results are claimed.

### Website
Open `index.html` directly (offline compatible) or use `python -m http.server 8000` from the project root, then visit http://localhost:8000 . The site does not need a backend. `presentation.html` links to the final talk. The PowerPoint is in `downloads/`. The original September 29 proposal is at `downloads/proposal.pdf` with the student ID redacted. Midterm PDF is the recovered October 29 results report without a student ID.

### Publishing
After reviewing the full results, create a new GitHub repo or copy the directory into your existing personal-site repository as `find-my-fit/`. Avoid overwriting the existing personal homepage. In the personal-site checkout:

```sh
git add find-my-fit/
git commit -m "Add CS566 Find My Fit project webpage"
git push
```

If GitHub Pages already serves the repository, the expected address is https://tmseils-eng.github.io/find-my-fit/ . Confirm it works in an incognito window, including source and presentation links. Do not edit after the Canvas Project Webpage assignment deadline. Check Canvas for your actual five-minute presentation slot; the course schedule lists Dec 8 and Dec 10 as remaining dates as of Dec 6.

### Files
- `experiment.py`: procedural data generator, CNN, HSV/HOG, weighted fusion, retrieval, metrics, bootstrap.
- `analyze.py`: figures and paired differences.
- `run_real.py`: DeepFashion2 selection/validation, pretrained and traditional feature evaluation.
- `retrieve.py`: command-line executable search.
- `test_experiment.py`: unit tests.
- `assets/results.json`, `metrics.csv`, `per_query.csv`, `analysis.json`: actual measured data.
- `assets/cnn.pt`: trained synthetic CNN weights.

Research references: Swain & Ballard, Color Indexing, IJCV 1991; Dalal & Triggs, Histograms of Oriented Gradients for Human Detection, CVPR 2005; Ge et al., DeepFashion2, CVPR 2019; Howard et al., Searching for MobileNetV3, ICCV 2019; Oquab et al., DINOv2, TMLR 2024.
