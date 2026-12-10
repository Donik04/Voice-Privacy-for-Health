# Source on the DKUCC LOGIN node, inside an SSH session opened with the reverse tunnel:
#     ssh -J amax-dku -R 127.0.0.1:18899:127.0.0.1:18899 dkucc        (laptop runs cluster/offline/laptop_proxy.py)
#     source health/cluster/offline/proxy_env.sh
# Routes git / pip / wget / curl / huggingface / torch.hub downloads through the laptop.
# Only works on the login node that the SSH session is on; compute nodes cannot see the tunnel.
_p="http://127.0.0.1:${PROXY_PORT:-18899}"
export http_proxy=$_p https_proxy=$_p HTTP_PROXY=$_p HTTPS_PROXY=$_p
# hf-mirror.com, conda and PyPI are reachable directly, so they bypass the tunnel
export no_proxy="localhost,127.0.0.1,.duke.edu,.dku.edu.cn,hf-mirror.com,.anaconda.org,pypi.org,files.pythonhosted.org"
export NO_PROXY=$no_proxy
unset _p
echo "proxy -> $https_proxy"
for u in https://github.com https://huggingface.co https://duke.app.box.com; do
  printf "  %-26s %s\n" "$u" "$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 "$u" || true)"
done
echo "(200/30x = reachable through the laptop; 000 = tunnel or laptop proxy not running)"
