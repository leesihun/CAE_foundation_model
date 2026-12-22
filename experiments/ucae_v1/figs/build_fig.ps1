# Compile the overview figure: Korean / English, full / panel (a) / panel (b).
Set-Location $PSScriptRoot
$langs = [ordered]@{ ko = ''; en = '\def\EN{1}' }
$parts = [ordered]@{ '' = ''; '_a' = '\def\ONLYA{1}'; '_b' = '\def\ONLYB{1}' }
foreach ($l in $langs.Keys) {
  foreach ($p in $parts.Keys) {
    $job = "overview_$l$p"
    $src = $langs[$l] + $parts[$p] + '\input{overview.tex}'
    xelatex -interaction=nonstopmode -jobname="$job" "$src" | Select-String -Pattern "^!" | Select-Object -First 3
    pdftoppm -png -r 220 -singlefile "$job.pdf" "$job"
  }
}
foreach ($f in 1, 2, 3) {
  xelatex -interaction=nonstopmode -jobname="encdec_$f" "\def\FIG{$f}\input{encdec.tex}" | Select-String -Pattern "^!" | Select-Object -First 3
  pdftoppm -png -r 220 -singlefile "encdec_$f.pdf" "encdec_$f"
}
Remove-Item *.aux, *.log -ErrorAction SilentlyContinue
