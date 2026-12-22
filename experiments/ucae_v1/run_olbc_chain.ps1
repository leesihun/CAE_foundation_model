# SUPERSEDED by olbc.py / olbc_eval.py (official splits). Old small-data chain, kept for the record.
# After the universal run: verify OLBC test files, preprocess, then scratch vs fine-tune on OLBC (small-data setting).
Set-Location "c:\Users\Lee\Desktop\Huni\Foundation_model\experiments\ucae_v1"
$d = "D:\CAE_datasets_raw\ariadne_olbc"
$recs = @{m1=18377676; m2=18377706; m3=18377727}

$size = @{m1=798404240; m2=798745336; m3=798165176}
$md5  = @{m1="b0c4aec2ac3e882df8a68fb59edd5097"; m2="30947a5215f60dd7b07e1992e8ceb7e8"; m3="e897ff040e29d780bf615926069e489f"}
function Get-TrueLength($p) { $fs = [System.IO.File]::Open($p, 'Open', 'Read', 'ReadWrite'); $n = $fs.Length; $fs.Close(); $n }

# 1. wait for the universal run
while (-not (Test-Path runs\universal\eval_final.json)) { Start-Sleep 60 }
"$(Get-Date -Format s) universal run finished"

# 2. wait for and verify the test files (re-download a file whose md5 does not match)
foreach ($m in "m1","m2","m3") {
  $p = Join-Path $d "${m}_test.nc"
  while ((Get-TrueLength $p) -lt $size[$m]) { Start-Sleep 60 }
  Start-Sleep 20
  $exp = $md5[$m]
  $got = (Get-FileHash $p -Algorithm MD5).Hash.ToLower()
  "$m md5 expected $exp got $got"
  if ($exp -ne $got) {
    "$m mismatch: re-downloading"
    Remove-Item $p -Force
    curl.exe -L -s -S --retry 20 --retry-delay 15 -o $p "https://zenodo.org/api/records/$($recs[$m])/files/test.nc/content"
    "$m re-downloaded md5 $((Get-FileHash $p -Algorithm MD5).Hash.ToLower())"
  }
}

# 3. preprocess (stop if a test file is still wrong or the preprocessing fails)
foreach ($m in "m1","m2","m3") {
  $got = (Get-FileHash (Join-Path $d "${m}_test.nc") -Algorithm MD5).Hash.ToLower()
  if ($got -ne $md5[$m]) { "$m md5 still wrong ($got): chain stopped"; exit 1 }
}
python preprocess_olbc.py m1 m2 m3
if ($LASTEXITCODE -ne 0) { "preprocess_olbc.py failed ($LASTEXITCODE): chain stopped"; exit 1 }

# 4. scratch vs fine-tune, same steps
python train.py --datasets olbc_m1 olbc_m2 olbc_m3 --steps 6000 --warmup 200 --eval_every 2000 --n_eval 100 --out runs/olbc_scratch 2>&1 | Where-Object { $_ -notmatch "NativeCommandError|CategoryInfo" }
if ($LASTEXITCODE -ne 0) { "scratch run failed ($LASTEXITCODE): chain stopped"; exit 1 }
python train.py --datasets olbc_m1 olbc_m2 olbc_m3 --steps 6000 --warmup 200 --eval_every 2000 --n_eval 100 --init runs/universal/model.pt --out runs/olbc_finetune 2>&1 | Where-Object { $_ -notmatch "NativeCommandError|CategoryInfo" }
"$(Get-Date -Format s) chain done"
