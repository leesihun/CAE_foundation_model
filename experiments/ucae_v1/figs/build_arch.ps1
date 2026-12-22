# Compile arch.tex (FIG 1-5) and encdec.tex (FIG 1-3) in Korean (deck) and English (paper): PDF + PNG.
param([string[]]$Only = @())
Set-Location $PSScriptRoot
$jobs = @()
foreach ($f in 1..5) { $jobs += ,@("arch", $f) }
foreach ($f in 1..3) { $jobs += ,@("encdec", $f) }
foreach ($j in $jobs) {
  $src = $j[0]; $f = $j[1]
  foreach ($l in "ko", "en") {
    $job = "${src}_${f}_$l"
    if ($Only.Count -gt 0 -and -not ($Only -contains $job)) { continue }
    $pre = if ($l -eq "en") { '\def\EN{1}' } else { '' }
    xelatex -interaction=nonstopmode -jobname="$job" "$pre\def\FIG{$f}\input{$src.tex}" | Select-String -Pattern "^!" -Context 0,3 | Select-Object -First 3
    pdftoppm -png -r 220 -singlefile "$job.pdf" "$job"
  }
}
Remove-Item *.aux, *.log -ErrorAction SilentlyContinue
