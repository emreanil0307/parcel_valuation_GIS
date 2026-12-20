# GitHub → Zenodo → hosted app (what only YOU can do)

## 1. GitHub (public repo)
```bash
git init && git add . && git commit -m "Initial project"
git branch -M main
git remote add origin https://github.com/<you>/<repo>.git && git push -u origin main
```
* Every member commits with **their own** git identity (`git config user.name/email`) so the history shows each contribution.
* Check `git status` - `data/raw/` and `data/private/` must NOT appear (they are in `.gitignore`).
* Fill in the TODO values in `config.py` (GITHUB_URL, ZENODO_DOI, HOSTED_URL), `README.md`, `CITATION.cff`, `.zenodo.json`.

## 2. Zenodo DOI
1. Log in at zenodo.org with GitHub → *Account → GitHub* → switch the repository **ON**.
2. On GitHub create a **Release** (e.g. `v1.0.0`). Zenodo archives it automatically and gives a DOI.
3. `.zenodo.json` makes all members authors and lists the supervisor. Check the record, then copy the DOI badge
   into `README.md` and the DOI into `config.py` (`ZENODO_DOI`).

## 3. Hosting (must run the Python backend)
**Streamlit Community Cloud** (easiest): share.streamlit.io → *New app* → repo, branch `main`, main file `app/app.py`.
`requirements.txt` is installed automatically. Commit the trained model (`models/`) and `data/backend/`, `data/processed/`
so the app starts with data.

**Hugging Face Spaces**: create a Space with SDK *Streamlit*; add this block at the top of `README.md`
```
---
title: Land Parcel Valuation
sdk: streamlit
app_file: app/app.py
---
```
**Notes**
* Free hosts have an ephemeral disk: retrained models/uploads are lost when the app restarts. Fine for the demo.
* The app makes **no** Earth Engine / Google Maps calls. The online basemap is optional (sidebar checkbox).
