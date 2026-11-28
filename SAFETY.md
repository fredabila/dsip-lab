# Safety, data and ethics rules

Every group member must read this before working on the project. It is short.

## 1. This is not a medical device

- Models trained with DSIP Lab are for **learning only**. Never use them to diagnose, screen or advise a real person, and don't say or suggest in a presentation that they could.
- A high accuracy on a public dataset says nothing about real clinical use. Report your results as "on dataset X, test split", and not as "detects cancer with 98% accuracy".
- In your report, state the limitations: dataset size, where the images came from, class imbalance, and the risk of data leakage (see the patient-level splitting section in [model/README.md](model/README.md)).

## 2. Medical data

- **Use public, de-identified research datasets only**, like the ones listed in `model/configs/`. Don't use images from hospitals, clinics, friends or family, even if someone offers them, unless your lecturer has arranged ethics approval.
- **Read and follow each dataset's licence.** Many are non-commercial or require citation. Cite every dataset in your report.
- **Never commit datasets or images to git.** `.gitignore` already blocks `model/data/`, archives and medical formats (`.dcm`, `.nii`, `.svs`, ...). DICOM files in particular can contain patient names and IDs in their headers.
- To share data within the group, use the dataset's original download link, a Kaggle dataset or a private shared drive, and not git, WhatsApp or a public link.
- Clear notebook outputs before committing (the pre-commit hook does this for you). Outputs can contain embedded dataset images.

## 3. Secrets

- Never commit API keys or tokens: `kaggle.json`, Roboflow keys, `.env` files, GitHub tokens. `.gitignore` blocks the common ones, and the `gitleaks` pre-commit hook scans every commit.
- Keep `kaggle.json` in `~/.kaggle/` (Windows: `C:\Users\<you>\.kaggle\`), outside the repo.
- On Colab/Kaggle, use the built-in **Secrets** panel instead of pasting keys into a cell.
- **If a secret is ever committed:** revoke it immediately (Kaggle → Settings → Expire API token). Then tell the group. Deleting the file in a later commit does **not** remove it from git history.

## 4. Models and demos

- Trained weights (`*.pt`, `*.onnx`, ...) are ignored by git. Share runs as a zip on a shared drive.
- `dsip demo --share` creates a **public** link. Only use it during your presentation, and stop it afterwards.
- The `backend/` example is for a local network or a classroom demo. Before putting it on the internet, set `ALLOWED_ORIGINS` to your app's address and add authentication.

## 5. One-time setup for every group member

```bash
cd dsip-lab
pip install pre-commit      # inside your activated venv
pre-commit install          # now the safety checks run on every commit
```

If a commit is blocked, read the message. It usually means you tried to commit a large file, a key or a notebook with outputs. Fix the problem instead of bypassing the check with `--no-verify`.

## 6. Licences of the tools

Training uses [Ultralytics YOLO](https://docs.ultralytics.com/), licensed **AGPL-3.0**. That is fine for a class project. If you publish the code or run the model as a public web service, the AGPL applies: your code must be released under a compatible licence.
