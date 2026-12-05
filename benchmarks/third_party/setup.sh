#!/usr/bin/env bash
# Fetch the third-party model code at pinned commits, copy the files the benchmarks use
# into importable packages next to this script, and apply the small patches in patches/.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/src"
mkdir -p "$SRC"

fetch() {  # arguments: repository URL, commit, folder name under src/
    if [ ! -d "$SRC/$3/.git" ]; then
        git clone -q "$1" "$SRC/$3"
    fi
    git -C "$SRC/$3" checkout -q "$2"
}

fetch https://github.com/piergiaj/pytorch-i3d          05783d11f9632b25fe3d50395a9c9bb51f848d6d pytorch-i3d
fetch https://github.com/0aqz0/SLR                      afc630cdaac7e80421f469eb013f3999fb088a3c SLR
fetch https://github.com/lshiwjx/2s-AGCN                953c14fc10883cd869646328f5d522e9e9282063 2s-AGCN
fetch https://github.com/Uason-Chen/CTR-GCN             e13d7582e281d06711eeecb380a472b278ae1663 CTR-GCN
fetch https://github.com/kenziyuliu/MS-G3D              2f927f47143c7242e4875ddb08727bf5396aab46 MS-G3D
fetch https://github.com/jackyjsy/CVPR21Chal-SLR        de6c53a6fbbc08a5d9a728e33614a4541836714c CVPR21Chal-SLR
fetch https://github.com/matyasbohacek/spoter           0f909bf92690772f43f0062be41860ed85b461ad spoter

put() {  # arguments: source file under src/, destination under this folder; converts line endings to LF
    mkdir -p "$(dirname "$HERE/$2")"
    tr -d '\r' < "$SRC/$1" > "$HERE/$2"
}

put pytorch-i3d/pytorch_i3d.py                      i3d/pytorch_i3d.py
cp  "$SRC/pytorch-i3d/models/rgb_imagenet.pt"       "$HERE/i3d/rgb_imagenet.pt"
put SLR/models/ConvLSTM.py                          rescrnn/ConvLSTM.py
put SLR/models/Attention.py                         rescrnn/Attention.py
put 2s-AGCN/model/agcn.py                           agcn/agcn.py
put CTR-GCN/model/ctrgcn.py                         ctrgcn/ctrgcn.py
for f in msg3d ms_gcn ms_gtcn ms_tcn mlp activation; do
    put "MS-G3D/model/$f.py"                        "msg3d/$f.py"
done
put MS-G3D/graph/tools.py                           msg3d/graph_tools.py
for f in decouple_gcn_attn dropSke dropT; do
    put "CVPR21Chal-SLR/SL-GCN/model/$f.py"         "slgcn/$f.py"
done
put spoter/spoter/spoter_model.py                   spoter/spoter_model.py

for p in agcn ctrgcn msg3d slgcn spoter; do
    (cd "$HERE" && patch -p1 --forward --silent < "patches/$p.patch")
done
for d in i3d rescrnn agcn ctrgcn msg3d slgcn spoter; do
    touch "$HERE/$d/__init__.py"
done
touch "$HERE/__init__.py"
echo "The third-party code is ready in $HERE"
