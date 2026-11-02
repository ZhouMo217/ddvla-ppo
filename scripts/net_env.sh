# 本机联网与 uv/HF 配置，由各安装脚本 source；日常使用时也可 source 它。
# 设置 PROJ（项目根目录）；工具缓存放在用户目录下、与项目分开，供其他项目共用。
PROJ=/mnt/workspace/data/jiangxu/ddvla-ppo
CACHE_ROOT=/mnt/workspace/data/jiangxu
export http_proxy=http://172.26.113.179:3128
export https_proxy=http://172.26.113.179:3128
export HTTP_PROXY=$http_proxy HTTPS_PROXY=$https_proxy
# 京东 PyPI 镜像（https://mirrors.jd.com/help/#pypi）；uv 与 pip 都读取
export UV_DEFAULT_INDEX=https://mirrors.jd.com/pypi/simple
export PIP_INDEX_URL=https://mirrors.jd.com/pypi/simple
export UV_HTTP_TIMEOUT=300
# uv、Python 解释器、缓存都放在共享盘，换 notebook 后 venv 仍可用
export PATH=$CACHE_ROOT/.local/bin:$PATH
export UV_PYTHON_INSTALL_DIR=$CACHE_ROOT/.uv-python
export UV_CACHE_DIR=$CACHE_ROOT/.uv-cache
export UV_PYTHON_PREFERENCE=only-managed
# HuggingFace 缓存（模型、LIBERO 资产等）也放共享盘
export HF_HOME=$CACHE_ROOT/.hf-home
# 实验日志用 SwanLab（不用 wandb）。API key 只放在共享盘上不进 git 的私有文件里
[ -f "$CACHE_ROOT/.secrets/swanlab.env" ] && source "$CACHE_ROOT/.secrets/swanlab.env"
