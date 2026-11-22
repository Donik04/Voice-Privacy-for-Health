#!/bin/bash
# Run on the DKUCC login node (no proxy). Tests whether each corpus can be downloaded directly.
#     bash health/check_dataset_access.sh
# "OK" = file bytes actually arrived (ranged request), so it can be downloaded with wget/curl.
check() {  # check <name> <url> <note>
  r=$(curl -sL -r 0-1023 -o /dev/null --max-time 25 -w "%{http_code} %{size_download}" "$2" 2>/dev/null)
  code=${r% *}; bytes=${r#* }
  if [[ $code =~ ^20[06]$ ]] && [ "${bytes:-0}" -gt 0 ]; then s="OK      "; else s="BLOCKED "; fi
  printf "%s %-28s http=%-4s %s\n" "$s" "$1" "$code" "$3"
}
echo "== dataset access from $(hostname)"
check "TORGO"            "https://www.cs.toronto.edu/~complingweb/data/TORGO/F.tar.bz2"       "public; health/download/download_torgo.sh"
check "Saarbruecken"     "https://zenodo.org/records/16874898/files/healthy.zip?download=1"  "public Zenodo"
check "Zenodo (site)"    "https://zenodo.org/api/records/16874898"                          "Zenodo API"
check "Androids"         "https://www.dropbox.com/s/2rurxlh70ihfki4/Androids-Corpus.zip?dl=1" "Dropbox"
check "Italian PD page"  "https://ieee-dataport.org/open-access/italian-parkinsons-voice-and-speech" "needs browser login anyway"
check "NeuroVoz page"    "https://zenodo.org/records/13647600"                              "restricted: needs approved access"
echo
echo "OK      -> download on the cluster."
echo "BLOCKED -> download on the laptop, then scp to the cluster."
