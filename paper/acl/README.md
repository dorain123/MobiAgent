# ACL working manuscript

The current AutoSearch framework manuscript is [autosearch.tex](autosearch.tex). Follow [AUTOSEARCH.md](AUTOSEARCH.md) for both the full paper and its companion study. See the [results ledger](../../research/acl/ANDROIDWORLD_METHOD_RESULTS_v1.md) for data boundaries and replication instructions.

## Earlier language study

The remaining instructions apply to `main.tex` and its external matrix figure.

This directory contains the anonymous working manuscript. The original `essay/` is retained separately in the development checkout and is not included in publication snapshots. Official ACL style identities are pinned in `template_provenance.json`. Published software archives omit `acl.sty`; obtain that exact official dependency before compiling. The bibliography style is included unchanged with its LPPL headers; code-only snapshots may omit it too. See `THIRD_PARTY_NOTICES.md`.

**Status: working draft, not submission ready.** The full four-condition matrix, fixed label-pairing diagnostic, original human-demonstration reference and automatic public diagnostics are complete. Actual independent language ratings, contribution assessment, final artifact review and author declarations remain incomplete. A successful LaTeX build is only a format check.

From this directory, obtain the missing dependency without overwriting an existing copy and verify its pinned hash:

```powershell
if (-not (Test-Path -LiteralPath acl.sty)) {
    Invoke-WebRequest -Uri https://raw.githubusercontent.com/acl-org/acl-style-files/d5adc823ff0f80f98c80405ca0ab66c68e684409/acl.sty -OutFile acl.sty
}
if ((Get-FileHash -LiteralPath acl.sty -Algorithm SHA256).Hash.ToLowerInvariant() -ne '19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de') {
    throw 'Official ACL dependency differs from the pinned version'
}
```

Build with a TeX Live installation containing `latexmk`, or run:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

In the development checkout, `research/acl/PROJECT.md`, `research/acl/readiness.json` and the fixed registrations distinguish complete evidence from planned work. Code-only snapshots can omit the first two; their root README defines the included scope. The new matrix figure and tables are generated from the verified complete summary with `collect.plot_grounding_results`. Never promote pending runs or old human-agreement statistics into manuscript results.

The review manuscript must not link to an identified development repository. Anonymous source packaging will preserve dependency attribution while omitting Git history, local paths, private screenshots and credentials.
