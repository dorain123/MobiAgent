# AutoSearch collection study

Use [autosearch.tex](autosearch.tex) for the framework paper. The shorter [collection_study.tex](collection_study.tex) builds the same experimental sections without the historical matrix or the framework discussion. Both include [collection_evidence.tex](collection_evidence.tex) so edits to the shared results stay synchronized. The older [main.tex](main.tex) remains the detailed investigation of language provenance and the historical training matrix.

These manuscripts are working drafts. The result ledger and experiment commands are in [the research notes](../../research/acl/ANDROIDWORLD_METHOD_RESULTS_v1.md). An anonymous submission needs an additional review of data rights, the scope of independent ratings, the artifact and author declarations. Do not include local screenshots, logs, weights or identifying repository URLs in an anonymous archive.

## Build

Run from this directory with TeX Live including `pgfplots`. Use the [pinned ACL styles](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409) and check their hashes. Public snapshots may omit both style files.

```powershell
$source = 'https://raw.githubusercontent.com/acl-org/acl-style-files/d5adc823ff0f80f98c80405ca0ab66c68e684409'
$styles = @{
    'acl.sty' = '19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de'
    'acl_natbib.bst' = '6fbb306202290f4b68e74ac1460a8b27398500cb6dfeb4492e74c457eae7cd1e'
}
foreach ($file in $styles.Keys) {
    if (-not (Test-Path -LiteralPath $file)) {
        Invoke-WebRequest -Uri "$source/$file" -OutFile $file
    }
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $styles[$file]) {
        throw "Unexpected official style file $file"
    }
}
pdflatex -interaction=nonstopmode -halt-on-error autosearch.tex
bibtex autosearch
pdflatex -interaction=nonstopmode -halt-on-error autosearch.tex
pdflatex -interaction=nonstopmode -halt-on-error autosearch.tex
pdflatex -interaction=nonstopmode -halt-on-error collection_study.tex
pdflatex -interaction=nonstopmode -halt-on-error collection_study.tex
```

For a line-numbered working copy with ACL author masking, build the review entry point from this same directory.

```powershell
pdflatex -interaction=nonstopmode -halt-on-error autosearch_review.tex
bibtex autosearch_review
pdflatex -interaction=nonstopmode -halt-on-error autosearch_review.tex
pdflatex -interaction=nonstopmode -halt-on-error autosearch_review.tex
pdflatex -interaction=nonstopmode -halt-on-error autosearch_review.tex
```

The bibliography for the framework paper combines the two existing study databases and `collection_references.bib`. The compact supplement has an inline bibliography. A successful PDF build checks formatting only. Keep the identified software repository and local review packets separate from any anonymous submission.
