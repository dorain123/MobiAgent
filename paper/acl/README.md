# ACL working manuscript

This directory preserves the original manuscript in `essay/` and uses an unmodified official ACL style pinned in `template_provenance.json`.

**Status: working draft, not submission ready.** Pending experiments, scientific novelty assessment, independent oracle evidence, artifact review and author declarations must be resolved before removing the draft notice. A successful LaTeX build is only a format check.

Build with a TeX Live installation containing `latexmk`, or run:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Use `research/acl/PROJECT.md`, `research/acl/readiness.json` and the experiment registrations to distinguish complete evidence from planned work. Tables must be regenerated from verified complete predictions before a submission candidate is built. Never promote pending runs or old human-agreement statistics into manuscript results.

The review manuscript must not link to an identified development repository. Anonymous source packaging will preserve dependency attribution while omitting Git history, local paths, private screenshots and credentials.
