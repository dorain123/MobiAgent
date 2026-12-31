# ACL working manuscript

This directory contains the anonymous working manuscript. The original `essay/` is retained separately in the development checkout and is not included in publication snapshots. Official ACL style identities are pinned in `template_provenance.json`; the full working archive includes them, while the code-only GitHub checkpoint requires obtaining them from the official source.

**Status: working draft, not submission ready.** The full four-condition matrix and fixed label-pairing diagnostic are complete. The original human-demonstration follow-up, actual independent language ratings, contribution assessment, final artifact review and author declarations remain incomplete. A successful LaTeX build is only a format check.

Build with a TeX Live installation containing `latexmk`, or run:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

In the development checkout, `research/acl/PROJECT.md`, `research/acl/readiness.json` and the fixed registrations distinguish complete evidence from planned work. Code-only snapshots can omit the first two; their root README defines the included scope. The new matrix figure and tables are generated from the verified complete summary with `collect.plot_grounding_results`. Never promote pending runs or old human-agreement statistics into manuscript results.

The review manuscript must not link to an identified development repository. Anonymous source packaging will preserve dependency attribution while omitting Git history, local paths, private screenshots and credentials.
